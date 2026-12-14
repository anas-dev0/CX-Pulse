"""Custom axial Transformer for discrete-time churn hazard.
Each customer = 9 monthly steps (Jan..Sep). Each step = a set of tokens:
  [CLS] + one token per raw BSS scalar (FT-Transformer per-feature tokenizer) + one token per categorical
  + one token for the engineered as-of snapshot vector (MLP).
Blocks alternate (a) attention across the tokens of a month and (b) causal attention across months per token slot.
Heads on the CLS of each month: product-specific hazard of churn next month (masked to the risk set) and
auxiliary next-month targets (flag_30, status != 'a', usage delta) that give dense supervision.
The Sep step (= October label) is supervised only for in-fold train customers (same folds as the GBDTs).
usage: python t1/23_axial_tf.py NAME [n_seeds] [key=value ...]   e.g. d=64 L=3 ep=12 aux=0.3 eng=1
"""
import sys, time, copy, numpy as np, pandas as pd, duckdb, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import average_precision_score as ap
from common import folds, full_eval, save_preds, CAT, DROP

name = sys.argv[1]; NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2
H = dict(d=64, L=3, heads=4, ep=12, bs=1024, lr=2e-3, wd=0.02, drop=0.1, aux=0.3, eng=1, w_oct=3.0, ema=0.995, nf=5, pre=0, pmask=0.2, kd=0.0, x=0, sd=0)
for kv in sys.argv[3:]:
    k, v = kv.split("="); H[k] = type(H[k])(float(v)) if not isinstance(H[k], int) else int(float(v))
print(name, H, flush=True)
torch.set_num_threads(2); dev = "cuda"; T = 9

c = duckdb.connect(); c.execute("SET threads=3; SET memory_limit='6GB'")
RAWNUM = ["usage_voix", "total_in", "outgoing_contacts", "incoming_contacts", "total_contacts", "outgoing_messages",
          "incoming_messages", "total_usage_data", "total_option", "total_sos", "total_bonus", "total_transfert",
          "total_forfait", "total_others", "revenu_op_voix", "revenu_op_data", "revenu_op_2en1", "rev_data",
          "total_rev_rbt", "revenu_conso", "total_rev_api", "total_rev_vas", "revenu_total", "total_recharge",
          "montant_achat_sos_data", "montant_achat_sos_voix", "montant_remb_sos_data", "montant_remb_sos_voix",
          "life_time", "flag_30", "flag_facturation", "y"]
RAWCAT = ["ligne_pdt", "offer_name", "type_offre", "prgname", "entity_type_name", "localisation", "contract_status",
          "entity_name", "site"]
raw = c.execute(f"""SELECT msisdn, month, {", ".join(x for x in RAWNUM if x != "y")}, {", ".join(RAWCAT)},
    CASE WHEN ligne_pdt='Mobile' THEN churn_mobile ELSE churn_max END y,
    CASE WHEN ligne_pdt='Mobile' THEN flag_30=1 ELSE contract_status='a' END at_risk
    FROM 'data/bss_history.parquet' WHERE month <= 202610 ORDER BY msisdn, month""").df()
cust, ci = np.unique(raw.msisdn.values, return_inverse=True); C = len(cust)
st = raw.month.values % 100 - 1                                   # Jan=0 .. Oct=9
cidx = pd.Series(np.arange(C), index=cust)

def tensor(vals, dtype, fill=0, steps=T + 1):
    out = np.full((C, steps) + vals.shape[1:], fill, dtype); out[ci, st] = vals; return out

# raw numeric tokens (Jan..Oct kept for targets; inputs use Jan..Sep only)
R = raw[RAWNUM].astype("float32").to_numpy()
R = np.sign(R) * np.log1p(np.abs(R)); rnan = np.isnan(R)
mu, sd = np.nanmean(R, 0), np.nanstd(R, 0) + 1e-6
R = np.where(rnan, 0, (R - mu) / sd).clip(-6, 6)
RAWX = tensor(R.astype(np.float16), np.float16); RAWN = tensor(rnan, bool, True)
PRES = tensor(np.ones(len(raw), bool), bool, False)
cat_card, cats = [], []
for col in RAWCAT:
    v = raw[col].astype(str).values; u, inv = np.unique(v, return_inverse=True)
    cnt = np.bincount(inv); inv = np.where(cnt[inv] < 30, 1, inv + 2)       # 0 = absent month, 1 = rare
    cats.append(inv); cat_card.append(len(u) + 2)
CATX = tensor(np.stack(cats, 1).astype(np.int64), np.int64)
y_raw = tensor(raw.y.fillna(0).values.astype(np.float32), np.float32)
risk = tensor(raw.at_risk.values, bool, False)
f30 = tensor(raw.flag_30.fillna(0).values.astype(np.float32), np.float32)
nona = tensor((raw.contract_status.values != "a").astype(np.float32), np.float32)
dat = tensor(np.log1p(raw.total_usage_data.fillna(0).clip(lower=0).values).astype(np.float32), np.float32)
prod_mobile = np.zeros(C, bool); prod_mobile[ci] = raw.ligne_pdt.values == "Mobile"
del raw, R, rnan

tr = pd.read_parquet("data/train.parquet"); te = pd.read_parquet("data/test.parquet")
is_train = np.zeros(C, bool); is_train[cidx[tr.msisdn].values] = True
is_test = np.zeros(C, bool); is_test[cidx[te.msisdn[te.msisdn.isin(cidx.index)]].values] = True

# labels / masks at step t (as-of month t -> event at t+1); step 8 = Sep -> Oct (train customers only)
Y = y_raw[:, 1:]; M = risk[:, :-1] & PRES[:, 1:]
M[:, 8] = risk[:, 8] & is_train
AUXY = np.stack([f30[:, 1:], nona[:, 1:], dat[:, 1:] - dat[:, :-1]], -1)
AUXM = PRES[:, :-1] & PRES[:, 1:]; AUXM[:, 8] = False                  # no aux targets from October
RAWX, RAWN, CATX, PRES = RAWX[:, :T], RAWN[:, :T], CATX[:, :T], PRES[:, :T]

# engineered as-of snapshot vectors (Feb..Sep -> steps 1..8)
ENG = None
if H["eng"]:
    f = c.execute("SELECT f.*" + (", x.* EXCLUDE (msisdn, month)" if H["x"] else "") + " FROM 'data/feat.parquet' f"
                  + (" LEFT JOIN 'data/feat_x.parquet' x USING (msisdn, month)" if H["x"] else "")).df()
    num = [x for x in f.columns if x not in DROP | set(CAT) | {"target_m"} and f[x].dtype.kind in "fiub" or str(f[x].dtype) in ("Int64", "boolean")]
    num = [x for x in num if x not in DROP]
    A = f[num].astype("float32").to_numpy(); A = np.sign(A) * np.log1p(np.abs(A)); an = np.isnan(A)
    A = np.where(an, 0, (A - np.nanmean(A, 0)) / (np.nanstd(A, 0) + 1e-6)).clip(-6, 6)
    A = np.concatenate([A, an[:, an.mean(0) > 0.001]], 1).astype(np.float16)
    ENG = np.zeros((C, T, A.shape[1]), np.float16); ENG[cidx[f.msisdn].values, f.month.values % 100 - 1] = A
    print("eng feats", A.shape[1], flush=True); del f, A, an
dfo = pd.DataFrame({"msisdn": cust[M[:, 8]], "ligne_pdt": np.where(prod_mobile[M[:, 8]], "Mobile", "FWA 5G"),
                    "y_next": Y[M[:, 8], 8]})
oct_c = np.where(M[:, 8])[0]
test_c = np.where(is_test & risk[:, 8])[0]
print(f"customers {C} | oct risk {len(oct_c)} pos {int(dfo.y_next.sum())} | test risk {len(test_c)}", flush=True)

class Block(nn.Module):
    def __init__(s, d, h, p):
        super().__init__()
        s.feat = nn.TransformerEncoderLayer(d, h, 2 * d, p, batch_first=True, norm_first=True, activation="gelu")
        s.time = nn.TransformerEncoderLayer(d, h, 2 * d, p, batch_first=True, norm_first=True, activation="gelu")
        s.register_buffer("causal", torch.triu(torch.full((T, T), float("-inf")), 1))
    def forward(s, x):                       # x [B, T, N, d]
        B, T_, N, d = x.shape
        x = s.feat(x.reshape(B * T_, N, d)).reshape(B, T_, N, d)
        x = x.transpose(1, 2).reshape(B * N, T_, d)
        x = s.time(x, src_mask=s.causal)
        return x.reshape(B, N, T_, d).transpose(1, 2)

class Net(nn.Module):
    def __init__(s):
        super().__init__(); d = H["d"]; nr = len(RAWNUM)
        s.w = nn.Parameter(torch.randn(nr, d) * 0.1); s.b = nn.Parameter(torch.zeros(nr, d))
        s.nan = nn.Parameter(torch.zeros(nr, d))                      # learned "missing" token per feature
        s.emb = nn.ModuleList([nn.Embedding(n, d) for n in cat_card])
        s.cls = nn.Parameter(torch.zeros(1, 1, 1, d)); s.absent = nn.Parameter(torch.zeros(d))
        s.month = nn.Embedding(T, d)
        if ENG is not None:
            s.eng = nn.Sequential(nn.Linear(ENG.shape[2], 2 * d), nn.GELU(), nn.Dropout(H["drop"]), nn.Linear(2 * d, d))
        s.blocks = nn.ModuleList([Block(d, H["heads"], H["drop"]) for _ in range(H["L"])])
        s.norm = nn.LayerNorm(d)
        s.hz = nn.Linear(d, 2)                                       # hazard logit per product
        s.auxh = nn.Linear(d, 3)
        s.mtok = nn.Parameter(torch.zeros(d))                         # [MASK] for self-supervised pre-training
        s.rw = nn.Parameter(torch.zeros(nr, d)); s.rb = nn.Parameter(torch.zeros(nr))   # per-feature reconstruction
    def forward(s, rx, rn, cx, pres, eng, mob, mask=None):
        B = rx.shape[0]
        tok = rx.unsqueeze(-1) * s.w + s.b
        tok = torch.where(rn.unsqueeze(-1), s.nan.expand_as(tok), tok)
        if mask is not None: tok = torch.where(mask.unsqueeze(-1), s.mtok.expand_as(tok), tok)
        parts = [s.cls.expand(B, T, 1, -1), tok, torch.stack([e(cx[..., i]) for i, e in enumerate(s.emb)], 2)]
        if eng is not None: parts.append(s.eng(eng).unsqueeze(2))
        x = torch.cat(parts, 2)
        x = torch.where(pres[..., None, None], x, s.absent.expand_as(x)) + s.month.weight[None, :, None, :]
        for blk in s.blocks: x = blk(x)
        if mask is not None:                                          # reconstruction of every raw scalar
            return (x[:, :, 1:1 + len(RAWNUM)] * s.rw).sum(-1) + s.rb
        h = s.norm(x[:, :, 0])                                        # CLS per month [B, T, d]
        hz = s.hz(h); hz = torch.where(mob[:, None], hz[..., 0], hz[..., 1])
        return hz, s.auxh(h)

# everything GPU-resident (~2 GB): batches are gathered on the device, no host->device copies per step
GD = {k: torch.from_numpy(v).to(dev) for k, v in dict(RAWX=RAWX, RAWN=RAWN, CATX=CATX, PRES=PRES, MOB=prod_mobile,
      Y=Y, AUXY=AUXY, AUXM=AUXM).items()}
if ENG is not None: GD["ENG"] = torch.from_numpy(ENG).to(dev)

def to_dev(j):
    j = torch.as_tensor(j, device=dev)
    return (GD["RAWX"][j].float(), GD["RAWN"][j], GD["CATX"][j], GD["PRES"][j],
            GD["ENG"][j].float() if ENG is not None else None, GD["MOB"][j])

ACC = [1]        # gradient-accumulation micro-batches per step; doubles on CUDA OOM
CHUNK = [1024]   # prediction chunk; halves itself on CUDA OOM (shared GPU)

def predict(net, idx):
    net.eval(); out = []; i = 0
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        while i < len(idx):
            try:
                out.append(torch.sigmoid(net(*to_dev(idx[i:i + CHUNK[0]]))[0][:, 8].float()).cpu().numpy()); i += CHUNK[0]
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if CHUNK[0] <= 32: raise
                CHUNK[0] //= 2; print(f"  OOM in predict -> chunk {CHUNK[0]}", flush=True)
    return np.concatenate(out)

def pretrain():
    """masked raw-token reconstruction over all customers (no labels, so done once and shared by every fold)"""
    path = f"out/pre_d{H['d']}_L{H['L']}_e{H['pre']}.pt"
    try: return torch.load(path)
    except FileNotFoundError: pass
    torch.manual_seed(7); np.random.seed(7)
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), H["lr"], weight_decay=H["wd"])
    nb = (C + H["bs"] - 1) // H["bs"]
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, H["lr"], total_steps=H["pre"] * nb, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    for ep in range(H["pre"]):
        net.train(); t0 = time.time(); tl = 0
        for j in np.array_split(np.random.permutation(C), nb):
            rx, rn, cx, pres, _, mob = to_dev(j)
            ok = ~rn & pres.unsqueeze(-1)
            mk = (torch.rand_like(rx) < H["pmask"]) & ok
            with torch.autocast("cuda", torch.float16):
                rec = net(rx, rn, cx, pres, None, mob, mask=mk)
            lo = (Fn.smooth_l1_loss(rec.float(), rx, reduction="none") * mk).sum() / mk.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); scaler.scale(lo).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); tl += lo.detach()
        print(f"  pre ep {ep} recon loss {tl.item()/nb:.4f} {time.time()-t0:.0f}s", flush=True)
    st = net.state_dict(); torch.save(st, path); return st

PRE = pretrain() if H["pre"] > 0 else None

def teacher(name):
    """soft targets [C, 9] from out/teacher_{name}.parquet (as-of month M -> step M-1); NaN where none."""
    t = pd.read_parquet(f"out/teacher_{name}.parquet")
    out = np.full((C, T), np.nan, np.float32)
    out[cidx[t.msisdn.values].values, t.month.values % 100 - 1] = t.p.values
    return torch.from_numpy(out).to(dev)

def train(oct_sup, seed, val=None, tch=None):
    torch.manual_seed(seed); np.random.seed(seed)
    W = M.astype(np.float32); W[:, 8] = W[:, 8] * oct_sup * H["w_oct"]
    use = np.where(W.sum(1) + AUXM.sum(1) > 0)[0]
    net = Net().to(dev)
    if PRE is not None: net.load_state_dict(PRE)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), H["lr"], weight_decay=H["wd"])
    nb = (len(use) + H["bs"] - 1) // H["bs"]
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, H["lr"], total_steps=H["ep"] * nb, pct_start=0.1)
    scaler = torch.amp.GradScaler(); Wt = torch.from_numpy(W).to(dev)
    for ep in range(H["ep"]):
        net.train(); t0 = time.time(); tl = 0
        for j in np.array_split(np.random.permutation(use), nb):
            jt = torch.as_tensor(j, device=dev)
            w, am = Wt[jt], GD["AUXM"][jt].float()
            # loss denominators over the FULL batch, so micro-batching gives exactly the same gradient
            dw = w.sum().clamp(min=1); da = am.sum().clamp(min=1)
            dk = ((w > 0) & ~torch.isnan(tch[jt])).sum().clamp(min=1) if tch is not None else None
            while True:
                try:
                    opt.zero_grad(set_to_none=True); lo_b = 0.
                    for jc in torch.tensor_split(jt, ACC[0]):
                        inp = to_dev(jc.cpu().numpy())
                        wc, yb, ay, amc = Wt[jc], GD["Y"][jc], GD["AUXY"][jc], GD["AUXM"][jc].float()
                        with torch.autocast("cuda", torch.float16):
                            hz, ax = net(*inp)
                        lo = Fn.binary_cross_entropy_with_logits(hz.float(), yb, weight=wc, reduction="sum") / dw
                        if H["aux"] > 0:
                            ax = ax.float()
                            la = (Fn.binary_cross_entropy_with_logits(ax[..., :2], ay[..., :2], reduction="none").sum(-1)
                                  + 0.5 * Fn.smooth_l1_loss(ax[..., 2], ay[..., 2], reduction="none")) * amc
                            lo = lo + H["aux"] * la.sum() / da
                        if tch is not None:                           # distillation from the GBDT teacher
                            tp = tch[jc]; km = (wc > 0) & ~torch.isnan(tp)
                            lk = Fn.binary_cross_entropy_with_logits(hz.float(), torch.nan_to_num(tp), reduction="none") * km
                            lo = lo + H["kd"] * lk.sum() / dk
                        scaler.scale(lo).backward(); lo_b = lo_b + lo.detach()
                    break
                except torch.OutOfMemoryError:                        # shared T4: shrink the micro-batch, keep the batch
                    opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    if ACC[0] >= 32: raise
                    ACC[0] *= 2; print(f"  OOM -> {ACC[0]} micro-batches per step", flush=True)
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update()
            sch.step(); tl += lo_b
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()): pe.lerp_(pn, 1 - H["ema"])
        if val is not None and (ep % 3 == 2 or ep == H["ep"] - 1):
            print(f"  ep {ep} loss {tl.item()/nb:.4f} valAP net {ap(val[1], predict(net, val[0])):.4f} ema {ap(val[1], predict(ema, val[0])):.4f} {time.time()-t0:.0f}s/ep", flush=True)
    return ema

oof = np.zeros(len(oct_c)); stt = np.zeros(len(test_c))
import os
for k, (a, b) in enumerate(folds(dfo)[:H["nf"]]):
    t = time.time(); sup = np.zeros(C, bool); sup[oct_c[a]] = True; ck = f"out/ck_{name}_f{k}.npy"
    if os.path.exists(ck): oof[b] = np.load(ck); print(f"fold {k} resumed", flush=True); continue
    for s in range(NSEED):
        net = train(sup, 100 * k + s + 1000 * H["sd"], val=(oct_c[b], dfo.y_next.values[b]) if s == 0 else None,
                    tch=teacher(str(k)) if H["kd"] > 0 else None)
        oof[b] += predict(net, oct_c[b]) / NSEED
    np.save(ck, oof[b]); print(f"fold {k} AP {ap(dfo.y_next.values[b], oof[b]):.4f} {time.time()-t:.0f}s", flush=True)
if H["nf"] < 5: sys.exit(0)                                     # quick mode: fold 0 only, no submission
print(name, "OOF", full_eval(dfo.msisdn.values, oof), flush=True)
sup = np.zeros(C, bool); sup[oct_c] = True
for s in range(NSEED): stt += predict(train(sup, 999 + s + 1000 * H["sd"], tch=teacher("all") if H["kd"] > 0 else None), test_c) / NSEED
save_preds(name, dfo.msisdn.values, oof, cust[test_c], stt)
