"""Streamlit dashboard that replays records through the API."""
import os
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("IDS_API_URL", "http://127.0.0.1:8000")
REPLAY = pd.read_csv(Path(__file__).with_name("replay.csv"))
FEATURES = [c for c in REPLAY.columns if c not in ("true_label", "subtype")]

st.set_page_config(page_title="IoT Intrusion Monitor", layout="wide")
st.title("IoT Intrusion Monitor")
st.caption("Replays held-out CICIoT2023 records through the detection API. Decision support only: no traffic is blocked.")

state = st.session_state
state.setdefault("position", 0)
state.setdefault("history", [])
state.setdefault("running", False)

with st.sidebar:
    batch_size = st.slider("Records per update", 1, 100, 20)
    delay = st.slider("Seconds between updates", 0.2, 3.0, 1.0)
    if st.button("Start"):
        state.running = True
    if st.button("Stop"):
        state.running = False
    if st.button("Reset"):
        state.position, state.history, state.running = 0, [], False

if state.running and state.position < len(REPLAY):
    chunk = REPLAY.iloc[state.position: state.position + batch_size]
    start = time.perf_counter()
    try:
        response = requests.post(f"{API_URL}/predict_batch", json={"records": chunk[FEATURES].to_dict("records")}, timeout=10)
        response.raise_for_status()
    except requests.RequestException as error:
        state.running = False
        st.error(f"Cannot reach the detection API at {API_URL}. Start it first with `uvicorn api:app`, "
                 f"then press Start again. ({type(error).__name__})")
        st.stop()
    round_trip_ms = 1000 * (time.perf_counter() - start)
    for (_, row), res in zip(chunk.iterrows(), response.json()["results"]):
        state.history.append({**res, "true_label": row["true_label"], "subtype": row["subtype"],
                              "latency_ms_per_record": round_trip_ms / len(chunk)})
    state.position += len(chunk)

history = pd.DataFrame(state.history)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records processed", f"{len(history):,}")
c2.metric("Alerts", f"{int(history['alert'].sum()):,}" if len(history) else "0")
c3.metric("Anomaly flags", f"{int(history['anomaly_flag'].sum()):,}" if len(history) else "0")
c4.metric("Mean latency per record (ms)", f"{history['latency_ms_per_record'].mean():.2f}" if len(history) else "-")

if len(history):
    left, right = st.columns(2)
    left.subheader("Predicted classes")
    left.bar_chart(history["label"].value_counts())
    right.subheader("Latency per record (ms)")
    right.line_chart(history["latency_ms_per_record"].reset_index(drop=True))
    st.subheader("Latest alerts")
    st.dataframe(history[history["alert"]].tail(20)[["label", "confidence", "anomaly_score", "anomaly_flag", "true_label", "subtype"]])

if state.running and state.position < len(REPLAY):
    time.sleep(delay)
    st.rerun()
