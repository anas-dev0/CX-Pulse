"""Build the averaged members used by the final T2 blend (submission_t2_v9_bagged.csv) from saved predictions.

  xgbp_deepg3       = mean of the deep XGBoost 5-fold runs, seeds 7 / 11 / 23 (oof + test)
  xgbp_deepg3_full  = OOF of xgbp_deepg3 (for blend and decision weights) + test of xgbp_deepg_bag
                      (the 5-seed refit on 100 % of train, from refit_full.py)
  seqtr_v2s6        = mean of the sequence-Transformer runs seqtr_v2s3 and seqtr_v2s3b (6 seeds)

usage: python src/average_members.py   (run after bench.py / dl.py / refit_full.py, see README)
"""
import numpy as np

from common import OUT


def mean_of(names, kind):
    return np.mean([np.load(OUT / f"{kind}_{n}.npy") for n in names], axis=0)


def main():
    for kind in ("oof", "test"):
        np.save(OUT / f"{kind}_xgbp_deepg3.npy", mean_of(["xgbp_deepg", "xgbp_deepg_s11", "xgbp_deepg_s23"], kind))
        np.save(OUT / f"{kind}_seqtr_v2s6.npy", mean_of(["seqtr_v2s3", "seqtr_v2s3b"], kind))
    np.save(OUT / "oof_xgbp_deepg3_full.npy", np.load(OUT / "oof_xgbp_deepg3.npy"))
    np.save(OUT / "test_xgbp_deepg3_full.npy", np.load(OUT / "test_xgbp_deepg_bag.npy"))
    print("wrote xgbp_deepg3, xgbp_deepg3_full, seqtr_v2s6 (oof + test)")


if __name__ == "__main__":
    main()
