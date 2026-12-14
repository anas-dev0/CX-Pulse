"""Custom deep-learning models for T2 (GPU).

ftt    : FT-Transformer (feature tokenizer + Transformer encoder + CLS), on the tabular features.
seqtr  : hybrid Transformer: tabular feature tokens + one token per earlier contact of the same customer
         (all complaints, timestamps/flags only: gap to the current contact, T2-vs-other contact, hour, weekday,
         CRM lag, site mentioned). Uses only contacts dated strictly before the current one.

usage: python src/dl.py ftt seqtr --extra kpi,ctx [--seeds 3]
Same 5 grouped folds, outputs and results file as bench.py.
"""
import os
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer

from common import (D, OUT, SEED, CAT_COLS, load, classes, folds, feature_cols, decode, wf1, save_preds,
                    honest_pp_gain)

warnings.filterwarnings("ignore")
DEV = "cuda"
L_HIST = 24


# ----------------------------------------------------------------------------- data
def tab_arrays(Xtr, Xva, Xte):
    num = [c for c in Xtr.columns if c not in CAT_COLS]
    imp = SimpleImputer(strategy="median")
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED)
    f = lambda X, fit=False: (qt.fit_transform(imp.fit_transform(X[num])) if fit
                              else qt.transform(imp.transform(X[num])))
    ntr, nva, nte = f(Xtr, True), f(Xva), f(Xte)
    mtr, mva, mte = (X[num].isna().values.astype(np.float32) for X in (Xtr, Xva, Xte))
    cats = []
    for c in CAT_COLS:
        vc = Xtr[c].astype(str).value_counts()
        keep = {v: i + 1 for i, v in enumerate(vc[vc >= 20].index)}
        cats.append([X[c].astype(str).map(keep).fillna(0).astype(int).values for X in (Xtr, Xva, Xte)])
    card = [max(int(cs[0].max()), int(cs[1].max()), int(cs[2].max())) + 1 for cs in cats]
    ctr, cva, cte = (np.stack([cs[i] for cs in cats], 1) for i in range(3))
    return (ntr, mtr, ctr), (nva, mva, cva), (nte, mte, cte), card


def history_tokens(contact_ids):
    """(n, L_HIST, 8) float tokens + (n, L_HIST) padding mask for each contact id."""
    r = pd.concat([pd.read_csv(D / "reclamations/reclamations_mobile_2026.csv"),
                   pd.read_csv(D / "reclamations/reclamations_maxbox_2026.csv")], ignore_index=True)
    t2 = pd.concat([pd.read_csv(D / "t2/train.csv", usecols=["contact_id"]),
                    pd.read_csv(D / "t2/test.csv", usecols=["contact_id"])])
    dt = pd.to_datetime(r.creation_date)
    r["t"] = dt.astype("int64") // 10**9
    r["in_t2"] = r.contact_id.isin(set(t2.contact_id)).astype(np.float32)
    r["hour"] = dt.dt.hour + dt.dt.minute / 60
    r["dow"] = dt.dt.dayofweek
    cm = dt.dt.year * 12 + dt.dt.month
    r["crm_lag"] = (r.mois_crm // 100 * 12 + r.mois_crm % 100 - cm).clip(0, 3)
    r["sitem"] = r.site_mentionne.notna().astype(np.float32)
    r = r.sort_values(["msisdn", "t"]).reset_index(drop=True)
    pos = {cid: i for i, cid in enumerate(r.contact_id.values)}
    start = r.groupby("msisdn").cumcount().values
    T = r.t.values
    feats = np.stack([r.in_t2.values, np.sin(2 * np.pi * r.hour / 24), np.cos(2 * np.pi * r.hour / 24),
                      np.sin(2 * np.pi * r.dow / 7), np.cos(2 * np.pi * r.dow / 7), r.crm_lag.values / 3,
                      r.sitem.values], 1).astype(np.float32)
    n = len(contact_ids)
    tok = np.zeros((n, L_HIST, 9), np.float32)
    pad = np.ones((n, L_HIST), bool)
    for k, cid in enumerate(contact_ids):
        i = pos[cid]
        first = i - start[i]
        j0 = i
        while j0 > first and T[j0 - 1] == T[i]:  # skip same-second contacts that sort after/before arbitrarily
            j0 -= 1
        lo = max(first, j0 - L_HIST)
        idx = np.arange(lo, j0)
        if len(idx) == 0:
            continue
        gap = (T[i] - T[idx]) / 3600.0
        m = len(idx)
        tok[k, -m:, 0] = np.log1p(gap) / 5
        tok[k, -m:, 1:8] = feats[idx]
        tok[k, -m:, 8] = np.arange(m, 0, -1) / L_HIST  # recency rank
        pad[k, -m:] = False
    return tok, pad


# ----------------------------------------------------------------------------- models
class NumTokenizer(nn.Module):
    """Grouped feature tokenizer: each block of G adjacent features (+ their missing flags) -> one token."""
    G = 8

    def __init__(self, n_num, d):
        super().__init__()
        self.n_tok = int(np.ceil(n_num / self.G))
        self.pad = self.n_tok * self.G - n_num
        self.w = nn.Parameter(torch.randn(self.n_tok, 2 * self.G, d) * (1 / np.sqrt(2 * self.G)))
        self.b = nn.Parameter(torch.zeros(self.n_tok, d))
        self.pos = nn.Parameter(torch.zeros(self.n_tok, d))

    def forward(self, x, m):
        if self.pad:
            x = nn.functional.pad(x, (0, self.pad))
            m = nn.functional.pad(m, (0, self.pad))
        z = torch.cat([x.view(len(x), self.n_tok, self.G), m.view(len(m), self.n_tok, self.G)], -1)
        return torch.einsum("btg,tgd->btd", z, self.w) + self.b + self.pos


class FTT(nn.Module):
    def __init__(self, n_num, card, K, d=64, layers=3, heads=8, drop=0.15, hist=False):
        super().__init__()
        self.num = NumTokenizer(n_num, d)
        self.cat = nn.ModuleList([nn.Embedding(c, d) for c in card])
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.hist = hist
        if hist:
            self.hproj = nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d))
            self.htype = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, drop, batch_first=True, norm_first=True,
                                         activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, K))

    def forward(self, x, m, c, h=None, hpad=None):
        toks = [self.cls.expand(len(x), -1, -1), self.num(x, m)]
        toks += [emb(c[:, i]).unsqueeze(1) for i, emb in enumerate(self.cat)]
        mask = None
        if self.hist:
            toks.append(self.hproj(h) + self.htype)
            n_fixed = sum(t.shape[1] for t in toks[:-1])
            mask = torch.cat([torch.zeros(len(x), n_fixed, dtype=torch.bool, device=x.device), hpad], 1)
        z = self.enc(torch.cat(toks, 1), src_key_padding_mask=mask)
        return self.head(z[:, 0])


class BELinear(nn.Module):
    """BatchEnsemble linear layer: shared W, per-member rank-1 scalings r (input), s (output) and bias."""

    def __init__(self, d_in, d_out, k, sign_init=False):
        super().__init__()
        self.w = nn.Linear(d_in, d_out, bias=False)
        r = torch.ones(k, d_in)
        if sign_init:
            r = torch.where(torch.rand(k, d_in) < 0.5, -1.0, 1.0)
        self.r = nn.Parameter(r)
        self.s = nn.Parameter(torch.ones(k, d_out))
        self.b = nn.Parameter(torch.zeros(k, d_out))

    def forward(self, z):  # z: (B, k, d_in)
        return self.w(z * self.r) * self.s + self.b


class TabM(nn.Module):
    """TabM (Gorishniy et al., ICLR 2025): MLP with BatchEnsemble layers, k implicit members trained jointly."""

    def __init__(self, n_num, card, K, k=32, d=512, layers=3, drop=0.15, **_):
        super().__init__()
        self.k = k
        self.cat = nn.ModuleList([nn.Embedding(c, 8) for c in card])
        d_in = 2 * n_num + 8 * len(card)
        dims = [d_in] + [d] * layers
        self.blocks = nn.ModuleList([BELinear(dims[i], dims[i + 1], k, sign_init=(i == 0)) for i in range(layers)])
        self.drop = nn.Dropout(drop)
        self.head_w = nn.Parameter(torch.randn(k, d, K) * (1 / np.sqrt(d)))
        self.head_b = nn.Parameter(torch.zeros(k, K))

    def forward(self, x, m, c):
        z = torch.cat([x, m] + [emb(c[:, i]) for i, emb in enumerate(self.cat)], 1)
        z = z.unsqueeze(1).expand(-1, self.k, -1)
        for blk in self.blocks:
            z = self.drop(torch.relu(blk(z)))
        return torch.einsum("bkd,kdc->bkc", z, self.head_w) + self.head_b  # (B, k, K) logits


def train_one(arrs_tr, ytr, arrs_va, yva, arrs_te, card, K, hist, seed, epochs=30, bs=256, arch="ftt"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_num = arrs_tr[0].shape[1]
    tabm = arch == "tabm"
    import os  # optional overrides for regularisation experiments: DL_DROP, DL_WD
    drop = float(os.environ.get("DL_DROP", 0.15))
    wd = float(os.environ.get("DL_WD", 3e-4 if tabm else 1e-4))
    net = (TabM(n_num, card, K, drop=drop) if tabm else FTT(n_num, card, K, hist=hist, drop=drop)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=wd)
    steps = epochs * int(np.ceil(len(ytr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3 if tabm else 1e-3, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    T = lambda a: [torch.tensor(v, device=DEV) for v in a]
    A, B, C = T(arrs_tr), T(arrs_va), T(arrs_te)
    Y = torch.tensor(ytr, device=DEV)
    yv = torch.tensor(yva, device=DEV)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)

    def predict(arrs):
        net.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(arrs[0]), 1024):
                o = net(*[a[i:i + 1024] for a in arrs]).float()
                out.append(torch.softmax(o, -1).mean(1) if o.dim() == 3 else torch.softmax(o, 1))
        return torch.cat(out)

    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Y), device=DEV)
        for i in range(0, len(Y), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                o = net(*[a[idx] for a in A])
                if o.dim() == 3:  # TabM: mean loss over the k members
                    loss = lossf(o.reshape(-1, o.shape[-1]), Y[idx].repeat_interleave(o.shape[1]))
                else:
                    loss = lossf(o, Y[idx])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        pv = predict(B)
        vl = nn.functional.nll_loss(torch.log(pv.clamp_min(1e-9)), yv).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(best_state)
    return predict(B).cpu().numpy(), predict(C).cpu().numpy(), best


def run(name, tr, te, cls, y, fl, seeds, tag):
    cols = feature_cols(tr)
    K = len(cls)
    hist = name == "seqtr"
    if hist:
        htr, ptr = history_tokens(tr.contact_id.values)
        hte, pte_ = history_tokens(te.contact_id.values)
    oof = np.zeros((len(tr), K))
    pte = np.zeros((len(te), K))
    t0 = time.time()
    for i, (a, b) in enumerate(fl):
        (ntr, mtr, ctr), (nva, mva, cva), (nte, mte, cte), card = tab_arrays(tr.loc[a, cols], tr.loc[b, cols], te[cols])
        f32 = lambda *v: [x.astype(np.float32) if x.dtype != np.int64 else x for x in v]
        A, B, C = f32(ntr, mtr, ctr), f32(nva, mva, cva), f32(nte, mte, cte)
        if hist:
            A += [htr[a], ptr[a]]
            B += [htr[b], ptr[b]]
            C += [hte, pte_]
        for s in range(seeds):
            pv, pt, vl = train_one(A, y[a], B, y[b], C, card, K, hist, SEED + 100 * (s + int(os.environ.get("DL_SEED_OFFSET", 0))), arch=name)
            oof[b] += pv / seeds
            pte += pt / (seeds * len(fl))
        print(f"  {name} fold {i}: wF1={wf1(tr.code.values[b], decode(oof[b], cls)):.4f} vloss={vl:.4f} "
              f"t={time.time() - t0:.0f}s", flush=True)
    true = tr.code.values
    s = wf1(true, decode(oof, cls))
    fold_s = [wf1(true[b], decode(oof[b], cls)) for _, b in fl]
    ll = -np.mean(np.log(np.clip(oof[np.arange(len(y)), y], 1e-12, 1)))
    base, pp = honest_pp_gain(oof, true, cls)
    full = name + tag
    save_preds(full, oof, pte, cls)
    row = dict(model=full, wF1=round(s, 4), wF1_std=round(np.std(fold_s), 4),
               acc=round(np.mean(decode(oof, cls) == true), 4), logloss=round(ll, 4),
               wF1_halfsplit_raw=round(base, 4), wF1_halfsplit_pp=round(pp, 4), n_features=len(cols),
               secs=round(time.time() - t0))
    print(row, flush=True)
    f = OUT / "bench_results.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--extra", default="kpi,ctx")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tr, te = load(extra=[e for e in args.extra.split(",") if e])
    cls, y = classes(tr)
    fl = folds(tr)
    for m in args.models:
        run(m, tr, te, cls, y, fl, args.seeds, args.tag)
