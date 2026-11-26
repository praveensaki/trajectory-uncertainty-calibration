"""Run the full experiment and write results + the HTML report.

Usage:
    python run_experiment.py            # full run (a few minutes on a laptop)
    python run_experiment.py --quick    # small run for smoke-testing

Results go to docs/ (index.html = interactive report, metrics.json = raw numbers),
so the report can be served directly with GitHub Pages.
"""

from __future__ import annotations

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent / "src"))

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from tuc.dataset import HORIZONS_S, make_dataset, split_by_episode
from tuc.methods import ConformalizedQR, EnsembleGaussian, QuantileRegression, SplitConformal
from tuc.metrics import coverage, interval_score, mean_width, width_error_correlation
from tuc.report import write_report

TARGET_ALPHA = 0.10  # nominal 90 % intervals
CURVE_ALPHAS = (0.5, 0.4, 0.3, 0.2, 0.1, 0.05)  # nominal 50 ... 95 %
DOMAIN_LABELS = {
    "nominal": "Nominal (in-distribution)",
    "dense_stop_go": "Shift: dense stop-and-go",
    "sensor_noise": "Shift: sensor noise",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()

    n_nominal, n_shift = (15, 6) if args.quick else (60, 20)
    t0 = time.time()

    # ---------------- Data ----------------
    X, Y, G = make_dataset("nominal", n_nominal, seed=args.seed)
    tr, cal, te = split_by_episode(G, seed=args.seed)
    test_sets = {"nominal": (X[te], Y[te])}
    for i, d in enumerate(["dense_stop_go", "sensor_noise"]):
        Xs, Ys, _ = make_dataset(d, n_shift, seed=args.seed + 100 * (i + 1))
        test_sets[d] = (Xs, Ys)
    print(f"train={len(tr)} cal={len(cal)} " +
          " ".join(f"test[{d}]={len(v[0])}" for d, v in test_sets.items()))

    results = {
        "config": {
            "target_coverage": 1 - TARGET_ALPHA,
            "horizons_s": list(HORIZONS_S),
            "n_train": int(len(tr)), "n_cal": int(len(cal)),
            "n_test": {d: int(len(v[0])) for d, v in test_sets.items()},
            "episodes": {"nominal": n_nominal, "shifted_each": n_shift},
            "seed": args.seed,
        },
        "domain_labels": DOMAIN_LABELS,
        "rows": [],    # one row per (horizon, method, domain) at the target level
        "curves": [],  # calibration curves for every horizon
        "ensemble_std": [],  # mean ensemble disagreement per domain (OOD signal)
        "shift_monitor": [],  # ensemble disagreement used as a shift / fallback trigger
    }

    for h_idx, h in enumerate(HORIZONS_S):
        y_tr, y_cal = Y[tr, h_idx], Y[cal, h_idx]
        ens = EnsembleGaussian(seed=args.seed).fit(X[tr], y_tr)
        qr = QuantileRegression(seed=args.seed).fit(X[tr], y_tr, alphas=CURVE_ALPHAS)
        methods = [
            ens,
            qr,
            SplitConformal(ens).fit(X[tr], y_tr, X[cal], y_cal),
            ConformalizedQR(qr).fit(X[tr], y_tr, X[cal], y_cal),
        ]
        # Uncertainty monitor: threshold = 95th percentile of ensemble disagreement
        # on nominal calibration data -> ~5 % false-alarm rate in nominal conditions.
        _, sd_cal = ens.predict(X[cal])
        threshold = float(np.quantile(sd_cal, 0.95))
        sd_nominal_test = ens.predict(test_sets["nominal"][0])[1]
        cqr = methods[3]

        for d, (Xd, Yd) in test_sets.items():
            yd = Yd[:, h_idx]
            _, sd = ens.predict(Xd)
            results["ensemble_std"].append({"horizon": h, "domain": d, "mean_std": float(sd.mean())})
            flagged = sd > threshold
            lo, hi = cqr.predict_interval(Xd, TARGET_ALPHA)
            inside = (yd >= lo) & (yd <= hi)
            auroc = None
            if d != "nominal":
                labels = np.r_[np.zeros(len(sd_nominal_test)), np.ones(len(sd))]
                auroc = float(roc_auc_score(labels, np.r_[sd_nominal_test, sd]))
            results["shift_monitor"].append({
                "horizon": h, "domain": d, "threshold": threshold,
                "flag_rate": float(flagged.mean()),
                "cqr_coverage_unflagged": float(inside[~flagged].mean()) if (~flagged).any() else None,
                "cqr_coverage_flagged": float(inside[flagged].mean()) if flagged.any() else None,
                "auroc_vs_nominal": auroc,
            })
            for m in methods:
                lo, hi = m.predict_interval(Xd, TARGET_ALPHA)
                results["rows"].append({
                    "horizon": h, "method": m.name, "domain": d,
                    "coverage": coverage(yd, lo, hi),
                    "mean_width": mean_width(lo, hi),
                    "interval_score": interval_score(yd, lo, hi, TARGET_ALPHA),
                    "width_error_spearman": width_error_correlation(yd, lo, hi),
                })
                curve = []
                for a in CURVE_ALPHAS:
                    lo_a, hi_a = m.predict_interval(Xd, a)
                    curve.append({"nominal": 1 - a, "empirical": coverage(yd, lo_a, hi_a)})
                results["curves"].append({"horizon": h, "method": m.name, "domain": d, "points": curve})
        print(f"horizon {h:.0f}s done ({time.time() - t0:.0f}s)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    write_report(results, out / "index.html")
    print(f"wrote {out / 'metrics.json'} and {out / 'index.html'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
