"""Functional tests of the detection API (run from this folder: python test_api.py).

Uses FastAPI's test client, so the API does not need to be running.
httpx is included in requirements.txt.
"""
import warnings
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

warnings.simplefilter("ignore")
import api  # noqa: E402

HERE = Path(__file__).resolve().parent
client = TestClient(api.app)
replay = pd.read_csv(HERE / "replay.csv")
features = replay.drop(columns=["true_label", "subtype"])
record = features.iloc[0].to_dict()
results = []


def check(name, condition, observed):
    results.append({"test": name, "observed": observed, "outcome": "Pass" if condition else "FAIL"})


r = client.get("/health")
check("Health check", r.status_code == 200 and r.json()["features"] == 36, f"{r.status_code} {r.json()}")

r = client.post("/predict", json={"features": record})
fields = {"label", "confidence", "anomaly_score", "anomaly_flag", "alert", "processing_ms"}
check("Single prediction", r.status_code == 200 and fields <= set(r.json()), f"{r.status_code} {r.json()}")

missing = {k: v for k, v in record.items() if k != "Rate"}
r = client.post("/predict", json={"features": missing})
check("Missing feature", r.status_code == 422 and "Rate" in r.text, f"{r.status_code} {r.json()}")

r = client.post("/predict", json={"features": {**record, "Rate": "abc"}})
check("Invalid value", r.status_code == 422, str(r.status_code))

r = client.post("/predict_batch", json={"records": features.iloc[:20].to_dict("records")})
check("Small batch", r.status_code == 200 and len(r.json()["results"]) == 20, f"{r.status_code}, {len(r.json()['results'])} results")

r = client.post("/predict_batch", json={"records": features.to_dict("records")})
out = pd.DataFrame(r.json()["results"])
check("Full replay", r.status_code == 200 and len(out) == len(replay),
      f"{r.status_code}, {len(out)} results, {int(out['alert'].sum())} alerts, {int(out['anomaly_flag'].sum())} anomaly flags")

print(pd.DataFrame(results).to_string(index=False))

# Replay outcome by true label (Table 19 of the report)
replay = replay.assign(pred=out["label"].values, alert=out["alert"].values, flag=out["anomaly_flag"].values)
summary = replay.groupby("true_label").agg(records=("pred", "size"),
                                            correct=("pred", lambda s: (s == replay.loc[s.index, "true_label"]).mean()),
                                            alert=("alert", "mean"), anomaly_flag=("flag", "mean"))
print((summary.assign(**{c: (100 * summary[c]).round(1) for c in ["correct", "alert", "anomaly_flag"]})).to_string())
