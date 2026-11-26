# Uncertainty Calibration for Vehicle Trajectory Prediction under Distribution Shift

A lightweight, reproducible experiment that asks two questions relevant to safety supervision of
learned autonomous-driving components:

1. **Do common uncertainty estimation methods give calibrated prediction intervals** for future
   vehicle motion in the conditions they were trained for?
2. **What happens to that calibration under distribution shift**, and can model uncertainty itself
   tell us when the shift is happening?

**[View the interactive report](docs/index.html)** (enable GitHub Pages on the `docs/` folder to view
it in the browser).

## Setup in brief

| | |
|---|---|
| **Data** | Stochastic highway car-following simulator: platoons of 8 heavy-duty vehicles, Intelligent Driver Model (IDM) with per-driver parameters + Ornstein-Uhlenbeck acceleration noise |
| **Task** | From 2 s of observed ego speed, gap and relative speed, predict longitudinal displacement 1, 2 and 3 s ahead |
| **Training / calibration** | Nominal free-flowing traffic only |
| **Test conditions** | Nominal (held-out episodes) · Dense stop-and-go traffic (scene shift) · Sensor noise on gap/speed (perception uncertainty propagating to the prediction) |
| **Methods** | Bootstrap MLP ensemble (epistemic) · Gradient-boosted quantile regression (aleatoric) · Split conformal prediction · Conformalized quantile regression (CQR) |
| **Metrics** | Empirical coverage, mean interval width, interval (Winkler) score, calibration curves, width-error rank correlation, shift-detection flag rate and AUROC |

## Key results (3 s horizon, nominal 90 % intervals)

| Method | Nominal | Dense stop-and-go | Sensor noise |
|---|---:|---:|---:|
| Ensemble (epistemic only) | 23.5 % | 31.0 % | 28.9 % |
| Quantile regression | 84.7 % | 41.5 % | 48.2 % |
| Split conformal | 88.2 % | 48.4 % | 15.8 % |
| Conformalized QR | 88.7 % | 45.7 % | 51.7 % |

- Ensemble disagreement alone badly under-covers: it captures model (epistemic) uncertainty but not
  the randomness of driver behaviour (aleatoric uncertainty).
- Conformal methods reach the 90 % target in nominal conditions.
- **All methods lose coverage under shift**: the conformal guarantee assumes calibration and test
  data are exchangeable.
- Ensemble disagreement still rises sharply under shift (3.4x and 10.4x). A monitor thresholded for
  ~5 % false alarms in nominal conditions flags 82 % and 99.5 % of shifted samples (AUROC 0.96 / 1.00).

**Takeaway for guardrails:** a calibrated interval is useful for sizing safety margins *inside* the
validated operating conditions, but it should be paired with an independent uncertainty / shift
monitor that triggers constrained operation or a fallback when those conditions no longer hold.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest              # 9 tests: simulator physics, metrics, conformal coverage
python run_experiment.py      # ~3 min; writes docs/index.html and docs/metrics.json
python run_experiment.py --quick   # faster smoke run
```

## Project structure

```
src/tuc/simulate.py   car-following simulator and the three operating conditions
src/tuc/dataset.py    feature/target construction, leakage-free split by episode
src/tuc/methods.py    ensemble, quantile regression, split conformal, CQR
src/tuc/metrics.py    coverage, width, interval score, width-error correlation
src/tuc/report.py     self-contained interactive HTML report (no external assets)
run_experiment.py     end-to-end pipeline
tests/                pytest suite
docs/                 generated report + raw metrics
```

## Limitations and next steps

- Simulated, longitudinal-only, single-lane data: absolute numbers are not claims about real traffic;
  the value is in the controlled comparison between methods and conditions.
- Next steps: repeat the protocol on a naturalistic dataset (e.g. highD), add multi-modal / 2D
  trajectory outputs, and try shift-aware calibration (e.g. adaptive conformal inference).

## References

- Treiber, Hennecke & Helbing (2000). Congested traffic states in empirical observations and microscopic simulations. *Physical Review E*.
- Lakshminarayanan, Pritzel & Blundell (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
- Romano, Patterson & Candès (2019). Conformalized quantile regression. *NeurIPS*.
- Angelopoulos & Bates (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*.
- Gneiting & Raftery (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*.

## License

MIT - see [LICENSE](LICENSE).
