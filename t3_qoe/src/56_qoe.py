"""Single builder for the T3 QoE score (SmartCare voice only). Default config = v23 (public 0.2080):
  late window 26/11-09/12, received share 0.8 + outgoing network success 0.2, confidence k=30, power 2;
  mobile customers with no call in the late window but calls in 12/11-25/11 get that earlier window's score;
  everyone else (Maxbox, mobile without calls) = neutral value (mobile mean), shown as "not evaluated" in the app.
Optional extra spec dimensions (cahier des charges, voice): drop_rate (call drops), slow_setup (alerting > 10 s).
usage:
  python src/56_qoe.py check                          -> rebuild v23 and compare with the submitted file
  python src/56_qoe.py export                         -> out/handover_v23/* (v23 voice tables; the T4 handover is v30c, built by src/66_export_v30c.py)
  python src/56_qoe.py <out.csv> start=2026-11-26 rec=0.8 net=0.2 drop=0 delay=0 k=30 p=2"""
import sys, os, datetime as dt, numpy as np, pandas as pd, importlib.util
spec = importlib.util.spec_from_file_location("f30", "src/30_formula.py")
_a = sys.argv; sys.argv = ["x"]; f30 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f30); sys.argv = _a
F = f30.F; MOB = F["product"] == "mobile"; END = dt.date(2026, 12, 9); FIRST = dt.date(2026, 11, 12); PRIOR = 20
NAMES = {"mt_unreach": "rec", "mo_netfail": "net", "drop_rate": "drop", "slow_setup": "delay"}
V = pd.read_parquet("data/voice_daily.parquet")
X = pd.read_parquet("data/voice.parquet", columns=["msisdn", "day", "drops", "alert_n", "alert_gt10s"]).groupby(["msisdn", "day"]).sum().reset_index()
V = V.merge(X, on=["msisdn", "day"], how="left").fillna({"drops": 0, "alert_n": 0, "alert_gt10s": 0})

def window(a, b):
    R = V[(V.day >= a) & (V.day <= b)].groupby("msisdn")[["calls", "mo", "mo_fail", "mt_ok", "drops", "alert_n", "alert_gt10s"]].sum()
    sm = lambda bad, n: ((R[bad] + PRIOR * R[bad].sum() / R[n].sum()) / (R[n] + PRIOR)).where(R[n] > 0)
    return pd.DataFrame({"mt_unreach": 1 - sm("mt_ok", "calls"), "mo_netfail": sm("mo_fail", "mo"),
                         "drop_rate": sm("drops", "calls"), "slow_setup": sm("alert_gt10s", "alert_n"), "calls": R.calls})

def scored(Wd, W, k):
    for c in NAMES: F[c] = F.msisdn.map(Wd[c])
    F["ctx_calls"] = F.msisdn.map(Wd.calls)
    lin = f30.score({"mobile": {c: v for c, v in W.items() if v > 0}}, k_calls=k)
    subs = pd.DataFrame({c: f30.subscore(F[c], MOB) for c in W if W[c] > 0})
    raws = F[list(NAMES)].copy()
    return lin, subs, raws, F.ctx_calls.fillna(0).copy()

def build(start=dt.date(2026, 11, 26), rec=.8, net=.2, drop=0., delay=0., k=30., p=2.):
    W = {"mt_unreach": rec, "mo_netfail": net, "drop_rate": drop, "slow_setup": delay}
    lL, sL, rL, cL = scored(window(start, END), W, k)
    lE, sE, rE, cE = scored(window(FIRST, start - dt.timedelta(days=1)), W, k)
    fb = MOB & (cL == 0) & (cE > 0)
    final = lL.copy(); final[MOB] = 100 * (final[MOB] / 100) ** p
    neutral = float(final[MOB].mean()); final[~MOB] = neutral
    final[fb] = 100 * (lE[fb] / 100) ** p
    pick = lambda a, b: a.where(~fb, b)
    out = pd.DataFrame({"msisdn": F.msisdn, "product": F["product"], "qoe_score": final,
                        "qoe_score_linear": pick(lL, lE), "calls": pick(cL, cE).astype(int),
                        "window": np.where(fb, "12/11-25/11", np.where(MOB & (cL > 0), "26/11-09/12", "none"))})
    for c in sL: out[f"sub_{NAMES[c]}"] = pick(sL[c], sE[c])
    for c in sL: out[f"rate_{NAMES[c]}"] = pick(rL[c], rE[c])
    out["evaluated"] = MOB & (out.calls > 0)
    return out, neutral, k

def write(out, path):
    from common import con, C
    sub = con(threads=2).execute(f"SELECT msisdn FROM read_csv_auto('{C}/t3_segmentation/sample_submission.csv')").df()
    s = out.set_index("msisdn").qoe_score
    sub["score"] = sub.msisdn.map(s).fillna(float(s[out["product"].values == "mobile"].mean())).clip(0, 100).round(4)
    assert len(sub) == 109465 and sub.msisdn.is_unique and sub.score.notna().all(); sub.to_csv(path, index=False)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        out, _, _ = build(); ref = pd.read_csv("submissions/t3_v23_late_k30_earlyfallback.csv").set_index("msisdn").score
        print("max diff vs submitted v23:", (out.set_index("msisdn").qoe_score.reindex(ref.index).round(4) - ref).abs().max())
    elif mode == "export":
        out, neutral, k = build(); ref = pd.read_csv("submissions/t3_v23_late_k30_earlyfallback.csv").set_index("msisdn").score
        d = (out.set_index("msisdn").qoe_score.reindex(ref.index).round(4) - ref).abs().max(); assert d < 1e-3, d
        out["confidence"] = (out.calls / (out.calls + k)).where(out.evaluated)
        out["rate_received"] = 1 - out.pop("rate_rec"); out = out.rename(columns={"sub_rec": "sub_received", "sub_net": "sub_netfail", "rate_net": "rate_netfail"})
        out["main_driver"] = np.where(out.evaluated, out[["sub_received", "sub_netfail"]].idxmin(axis=1).str[4:], None)
        out = out.merge(F[["msisdn", "ctx_home_site", "ctx_gov"]].rename(columns={"ctx_home_site": "home_site", "ctx_gov": "governorate"}), on="msisdn")
        out = out[["msisdn", "product", "qoe_score", "qoe_score_linear", "evaluated", "confidence", "calls", "window", "home_site",
                   "governorate", "sub_received", "sub_netfail", "rate_received", "rate_netfail", "main_driver"]].round(5)
        os.makedirs("out/handover_v23", exist_ok=True); out.to_parquet("out/handover_v23/t3_scores_customer.parquet", index=False)
        ev = out[out.evaluated].copy(); q25 = ev.qoe_score_linear.quantile(.25); ev["worst_quarter"] = ev.qoe_score_linear <= q25
        agg = {"customers_evaluated": ("msisdn", "count"), "mean_qoe_score": ("qoe_score", "mean"), "mean_qoe_score_linear": ("qoe_score_linear", "mean"),
               "share_worst_quarter": ("worst_quarter", "mean"), "mean_sub_received": ("sub_received", "mean"), "mean_sub_netfail": ("sub_netfail", "mean")}
        for g, fn in (("home_site", "site"), ("governorate", "gov")):
            ev.groupby(g).agg(**agg).round(3).reset_index().to_parquet(f"out/handover_v23/t3_scores_{fn}.parquet", index=False)
        print("max diff vs v23", d, "| customers", len(out), "evaluated", int(out.evaluated.sum()), "| window", out.window.value_counts().to_dict(),
              "| neutral", round(neutral, 3), "| q25", round(q25, 2), "| sites", ev.home_site.nunique(), "| drivers", out.main_driver.value_counts().to_dict())
    else:
        kw = dict(a.split("=") for a in sys.argv[2:]); kw = {k: (dt.date.fromisoformat(v) if k == "start" else float(v)) for k, v in kw.items()}
        out, _, _ = build(**kw); write(out, mode)
        ref = pd.read_csv("submissions/t3_v23_late_k30_earlyfallback.csv").set_index("msisdn").score
        print(f"{kw} -> wrote {mode} | corr with v23 {np.corrcoef(out.set_index('msisdn').qoe_score.reindex(ref.index), ref)[0, 1]:.4f}")
