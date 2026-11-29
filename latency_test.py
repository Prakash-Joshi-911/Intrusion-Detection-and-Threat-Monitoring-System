"""Experiment E5: latency and throughput of the API."""
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
OUT = HERE / "latency_results"
PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
BUDGET_MS = 100
REQUESTS, WARMUP, REPEATS = 1_000, 50, 3
BATCH_SIZES, BATCH_REQUESTS = [1, 10, 100, 1000], 20

if "--quick" in sys.argv:
    REQUESTS, WARMUP, REPEATS = 100, 10, 1

OUT.mkdir(exist_ok=True)
replay = pd.read_csv(HERE / "replay.csv")
features = replay.drop(columns=["true_label", "subtype"])

server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--app-dir", str(HERE),
                           "--port", str(PORT), "--log-level", "warning"])
try:
    for _ in range(120):
        try:
            if requests.get(f"{URL}/health", timeout=1).ok:
                break
        except requests.ConnectionError:
            time.sleep(0.5)
    else:
        raise RuntimeError("API did not start")

    session = requests.Session()
    latency_rows, throughput_rows = [], []
    for repeat in range(1, REPEATS + 1):
        records = features.sample(REQUESTS + WARMUP, replace=True, random_state=repeat).to_dict("records")
        for i, rec in enumerate(records):
            start = time.perf_counter()
            reply = session.post(f"{URL}/predict", json={"features": rec}).json()
            elapsed = 1000 * (time.perf_counter() - start)
            if i >= WARMUP:
                latency_rows.append({"repeat": repeat, "end_to_end_ms": elapsed, "server_ms": reply["processing_ms"]})
        for size in BATCH_SIZES:
            batch = features.sample(size, replace=size > len(features), random_state=repeat).to_dict("records")
            start = time.perf_counter()
            for _ in range(BATCH_REQUESTS):
                session.post(f"{URL}/predict_batch", json={"records": batch})
            seconds = time.perf_counter() - start
            throughput_rows.append({"repeat": repeat, "batch_size": size,
                                    "ms_per_request": 1000 * seconds / BATCH_REQUESTS,
                                    "records_per_second": BATCH_REQUESTS * size / seconds})
finally:
    server.terminate()
    server.wait()

latency = pd.DataFrame(latency_rows)
latency.to_csv(OUT / "E5_latency_raw.csv", index=False)
summary = latency.groupby("repeat")["end_to_end_ms"].describe(percentiles=[0.5, 0.95, 0.99]).round(3)
summary["meets_budget_p95"] = summary["95%"] < BUDGET_MS
summary.to_csv(OUT / "E5_latency_summary.csv")
throughput = (pd.DataFrame(throughput_rows).groupby("batch_size")[["ms_per_request", "records_per_second"]]
              .agg(["mean", "std"]).round(2))
throughput.to_csv(OUT / "E5_throughput.csv")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(latency["end_to_end_ms"], bins=50, color="#2E75B6")
ax.axvline(latency["end_to_end_ms"].quantile(0.95), color="#C55A11", linestyle="--", label="95th percentile")
ax.axvline(BUDGET_MS, color="black", linestyle=":", label=f"{BUDGET_MS} ms budget")
ax.set_xlabel("End-to-end latency per request (ms)")
ax.set_ylabel("Requests")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "E5_latency_histogram.png", dpi=200)

print(summary.to_string())
print(throughput.to_string())
print("Results saved in", OUT)
