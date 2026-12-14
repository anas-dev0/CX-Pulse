"""Voice experience rates per customer, each with its natural denominator (smoothed, prior = 20 calls):
  mo_netfail   outgoing calls that the network failed to set up            failure / MO
  mo_notdone   outgoing calls that did not get through (busy, no answer,   user_failure / MO
               invalid number, service abort...)
  mo_incompl   outgoing calls not completed at all                         (MO - success) / MO
  mt_reach     share of the customer's calls that are successfully received MT success / all calls
               (a phone that is off, out of coverage or unreachable receives fewer calls)
  abn_release  calls released by the network rather than by a party        intelligent / all
  busy_noans   outgoing calls ending busy / no answer                       cause 1,2 on MO / MO
"""
import numpy as np, pandas as pd
from evalkit import evaluate

PRIOR = 20
V = pd.read_parquet("data/voice_causes.parquet")
V["cause"] = V["cause"].astype(str)
g = lambda m: V[m].groupby("msisdn").n.sum()
mo, mt = V.direction == "MO", V.direction == "MT"
R = pd.DataFrame({
    "calls": g(V.n > 0), "mo": g(mo), "mt": g(mt),
    "mo_fail": g(mo & (V.connection_status == "failure")),
    "mo_ufail": g(mo & (V.connection_status == "user_failure")),
    "mo_ok": g(mo & (V.connection_status == "success")),
    "mt_ok": g(mt & (V.connection_status == "success")),
    "netrel": g(V.rel_dir == "intelligent"),
    "busy_noans": g(mo & V.cause.isin(["1", "2", "6"])),
}).fillna(0)


def sm(bad, n):
    mean = R[bad].sum() / R[n].sum()
    return ((R[bad] + PRIOR * mean) / (R[n] + PRIOR)).where(R[n] > 0)


R["mo_netfail"] = sm("mo_fail", "mo")
R["mo_notdone"] = sm("mo_ufail", "mo")
R["mo_notok"] = R.mo - R.mo_ok
R["mo_incompl"] = sm("mo_notok", "mo")
R["mt_unreach"] = 1 - sm("mt_ok", "calls")        # higher = worse (fewer successfully received calls)
R["abn_release"] = sm("netrel", "calls")
R["busy_noans_r"] = sm("busy_noans", "mo")
R = R[["mo_netfail", "mo_notdone", "mo_incompl", "mt_unreach", "abn_release", "busy_noans_r"]]
R.to_parquet("data/voice_rates.parquet")

F = pd.read_parquet("data/features.parquet")
F = F.merge(R, left_on="msisdn", right_index=True, how="left")
m = F["product"] == "mobile"
for kind in ("sep_oct", "oct", "6m"):
    print("== proxy", kind)
    for f in R.columns:
        x = F[f].where(m).fillna(F[f][m].median())
        p, s, n = evaluate(F, -x, kind=kind, product="mobile")
        print(f"{f:14s} pearson {p:+.4f}  spearman {s:+.4f}  pairs {n}")
