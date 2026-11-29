# API, dashboard and latency test

This folder serves the trained IoT intrusion detection model through a FastAPI service, and measures its latency (Experiment E5).

## Files and their purpose

| File | Purpose |
|---|---|
| `api.py` | FastAPI service that classifies traffic records (`/health`, `/predict`, `/predict_batch`) |
| `dashboard.py` | Streamlit dashboard that replays held-out records through the API |
| `latency_test.py` | Experiment E5: latency and throughput of the API |
| `xgb_model.ubj` | Trained XGBoost classifier, saved in XGBoost's own format |
| `ids_bundle_portable.joblib` | Feature list, class names and Isolation Forest used with `xgb_model.ubj` |
| `ids_bundle.joblib` | Original Colab export (kept unchanged) |
| `replay.csv` | 2,400 held-out CICIoT2023 records used by the dashboard and the latency test |
| `requirements.txt` | Package versions tested for running the system |
| `model_versions.txt` | Package versions used for training in Colab |

## Setup

From this folder, install the packages:

```
python -m pip install -r requirements.txt
```

## Running the system

1. Start the API in one terminal:
   ```
   python -m uvicorn api:app
   ```
   Check it at http://127.0.0.1:8000/health.
2. Start the dashboard in a second terminal:
   ```
   python -m streamlit run dashboard.py
   ```
   It opens at http://localhost:8501. Press **Start** in the sidebar.
3. Run Experiment E5 (it starts its own copy of the API on port 8765, so steps 1 and 2 are not needed):
   ```
   python latency_test.py
   ```
   Add `--quick` for a short run. Results are saved in `latency_results`.

## How the dashboard works

The dashboard does not monitor live network traffic. It replays the records in `replay.csv`, a set of records the model did not see during training, sending a batch to the API at each update to simulate traffic arriving in real time. For each record:

- the XGBoost classifier predicts one of five classes: Benign, DDoS, Reconnaissance, ARP Spoofing or Brute Force;
- the Isolation Forest gives an anomaly score, and the record is flagged as an anomaly when the score is above the threshold set during training;
- an alert is raised when the predicted class is not Benign or the record is flagged as an anomaly.

`replay.csv` also contains attack families that were held out from training (DNS Spoofing, DoS, Mirai and Web-based), to show whether unseen attacks still raise alerts. The **Latest alerts** table shows each prediction next to the true label.

## Notes

- `api.py` loads `ids_bundle_portable.joblib` with `xgb_model.ubj` when they are present. Its predictions are identical to the original Colab model.
- Loading the model may print a scikit-learn `InconsistentVersionWarning`, because the installed scikit-learn is newer than the one used in Colab. This was checked and the results are unchanged.
