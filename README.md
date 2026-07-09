# Multi-Domain Telemetry Forecasting & Anomaly Detection Platform

One anomaly detection and forecasting framework applied to two control-system telemetry
domains: CubeSat attitude/power telemetry and EV fleet battery/motor telemetry. All data
is synthetically simulated (no physical hardware); faults are injected at known locations
so precision/recall/F1/MCC can be measured against ground truth.

## Structure

- `simulate.py` — synthetic telemetry generators for CubeSat and EV fleet, with injected faults
- `features.py` — rolling-window, rate-of-change, cross-sensor correlation features, Chi-squared feature selection
- `forecast.py` — LSTM/GRU sequence forecaster (PyTorch), ARIMA baseline, forecast-deviation anomaly scoring
- `detect.py` — Random Forest, XGBoost, LightGBM, CatBoost ensemble classifiers, Isolation Forest baseline, evaluation metrics
- `visualize.py` — forecast/anomaly dashboard plots, model comparison bar charts, cross-domain F1 heatmap
- `run_pipeline.py` — end-to-end run: both domains, ensemble comparison, ARIMA deviation flags
- `lstm_demo.py` — standalone LSTM/GRU forecasting demo (run on Kaggle GPU, torch required)

## Usage (Kaggle)

```bash
pip install -r requirements.txt
python run_pipeline.py      # ensemble anomaly detection + ARIMA baseline, both domains
python lstm_demo.py         # LSTM/GRU forecasting demo, requires GPU for speed
```

## Results snapshot (synthetic data, single run)

| Domain   | Model          | Precision | Recall | F1    | MCC   |
|----------|----------------|-----------|--------|-------|-------|
| CubeSat  | XGBoost        | 0.970     | 0.789  | 0.870 | 0.824 |
| CubeSat  | Isolation Forest | 0.900   | 0.068  | 0.126 | 0.193 |
| EV Fleet | CatBoost       | 0.987     | 0.983  | 0.985 | 0.979 |
| EV Fleet | Isolation Forest | 0.875   | 0.053  | 0.100 | 0.172 |

Supervised boosting ensembles substantially outperform the unsupervised Isolation Forest
baseline on both domains, consistent with published CubeSat telemetry anomaly detection
benchmarks (Random Forest/XGBoost-style models outperform density-based unsupervised
methods on labeled fault data).

## Notes

- Feature engineering (`features.py`) is fully shared across both domains — same rolling-window
  and correlation logic, just different sensor column sets.
- The ARIMA/LSTM forecast-deviation approach flags anomalies as a leading indicator (deviation
  from expected trajectory), complementary to the ensemble classifiers which use engineered
  features directly.
- Adjust `fault_rate` in `simulate.py` to control class imbalance for stress-testing precision/recall tradeoffs.
