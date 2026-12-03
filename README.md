# IoT Intrusion Detection System: Setup and Run Guide

This folder contains the local prototype: a FastAPI detection service, a Streamlit monitoring dashboard, a functional test script and the latency experiment (E5). Model training (E1 to E4) is done in Google Colab with the notebook in `../Notebooks`.

Dataset: [click-here](https://drive.google.com/file/d/1gzbdyh5SAwmDiAp3HXCB7n3Q-B0kNAD_/view?usp=sharing)

> Dataset sise is **1.33GB** so that it is hard to upload whole file in github

## Contents

| File | Purpose |
|---|---|
| `api.py` | FastAPI detection service (`/health`, `/predict`, `/predict_batch`) |
| `dashboard.py` | Streamlit dashboard that replays held-out records through the API |
| `test_api.py` | Functional tests of the API |
| `latency_test.py` | Experiment E5: latency and throughput |
| `xgb_model.ubj` + `ids_bundle_portable.joblib` | Trained XGBoost model and Isolation Forest (loaded by `api.py`, works on Windows) |
| `ids_bundle.joblib` | Original Colab export (loads on Linux only, kept for reference) |
| `replay.csv` | 2,400 held-out CICIoT2023 records used by the dashboard and tests |
| `requirements.txt` | Tested package versions |
| `model_versions.txt` | Package versions used for training in Colab |
| `analysis` | It contains the results of notebook and diagrams used in the discretion |

## Prerequisites

- Windows 10 or 11 (64-bit). macOS and Linux are covered in a short section below.
- Python 3.14, 64-bit (the version the app was tested with).
- Internet access for the first package install. No GPU is needed.

| Component | Address |
|---|---|
| API | http://127.0.0.1:8000 (interactive docs at `/docs`) |
| Dashboard | http://localhost:8501 |
| Latency test | Starts its own API on port 8765 |

## Windows setup

### 1. Install Python

1. Download the Python 3.14 Windows installer (64-bit) from https://www.python.org/downloads/windows/.
2. Run it and tick **Add python.exe to PATH** before clicking **Install Now**.
3. Open a new PowerShell window and check the installation:
   ```powershell
   py --version
   ```

### 2. Open the project folder

The path contains spaces, so keep the quotes:

```powershell
cd "<path to>\Code\streamlit"
```

### 3. Create and activate a virtual environment

Command Prompt (CMD):

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

The prompt now starts with `(.venv)`. Activate the environment again in every new terminal you open for this project.

### 4. Install the packages

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Run the system

Use two terminals, both opened in this folder with `.venv` activated.

**Terminal 1: start the API**

```powershell
python -m uvicorn api:app
```

Wait for `Uvicorn running on http://127.0.0.1:8000`, then open http://127.0.0.1:8000/health. It should return `{"status":"ok","model":"XGB","features":36}`.

**Terminal 2: start the dashboard**

```powershell
python -m streamlit run dashboard.py
```

The dashboard opens at http://localhost:8501. Press **Start** in the sidebar. Use **Stop** to pause and **Reset** to replay from the beginning.

Stop either program with `Ctrl + C`.

### 6. Run the tests

The API does not need to be running for this step.

```powershell
python test_api.py
```

Expected result: six tests, all marked `Pass`, followed by a detection summary per true label.

### 7. Run the latency experiment (E5)

Close the API from step 5 first (it is not needed, the script starts its own on port 8765).

```powershell
python latency_test.py --quick
```

`--quick` runs a short check with 100 requests. Remove it for the full run used in the report (1,000 requests, repeated 3 times). Results are written to `latency_results\`.

## Common Windows issues

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same window, then activate again. This applies only to the current window. Alternatively, use CMD. |
| `python` or `py` is not recognised, or the Microsoft Store opens | Reinstall Python with **Add python.exe to PATH** ticked, or turn off the `python.exe` entries in **Settings > Apps > Advanced app settings > App execution aliases**. Open a new terminal afterwards. |
| `No module named uvicorn` (or `streamlit`, `fastapi`) | The virtual environment is not active in that terminal. Run the activate command from step 3. |
| Dashboard shows `Cannot reach the detection API` | Start the API in Terminal 1 first, then press **Start** again. |
| `[WinError 10048]` or `address already in use` | Another program is using the port. Close the other API window, or start it on another port: `python -m uvicorn api:app --port 8001`, then in Terminal 2 run `$env:IDS_API_URL="http://127.0.0.1:8001"` (CMD: `set IDS_API_URL=http://127.0.0.1:8001`) before starting the dashboard. |
| Windows Firewall prompt | Click **Allow** or **Cancel**. Both work, because the app only uses `127.0.0.1` (this computer). |
| `InconsistentVersionWarning` from scikit-learn | Expected. The model was trained with scikit-learn 1.6.1 in Colab. The results were checked and are unchanged. |
| Error when loading `ids_bundle.joblib` | Keep `ids_bundle_portable.joblib` and `xgb_model.ubj` in this folder. `api.py` uses them first; the original Colab file loads on Linux only. |

## macOS and Linux

The steps are the same, with these commands:

```bash
cd "<path to>/MSc Final/Code/streamlit"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn api:app              # terminal 1
python -m streamlit run dashboard.py   # terminal 2
```

On macOS, if XGBoost reports a missing `libomp`, install it with `brew install libomp`.

## Running the training notebook in Google Colab

Notebook: `../Notebooks/IoT_IDS_Training.ipynb`. It needs a Google account. The local app above already includes the trained model, so this step is only needed to reproduce training.

### 1. Open the notebook

1. Go to https://colab.research.google.com and choose **File > Upload notebook**.
2. Select `IoT_IDS_Training.ipynb`.

### 2. Select the runtime

**Runtime > Change runtime type > T4 GPU > Save.** The notebook also runs on CPU (it prints `GPU: not available, CPU in use`), but XGBoost training is much slower.

### 3. Provide the dataset

The notebook mounts Google Drive and stores everything in `MyDrive/IoT_IDS`. Choose one option:

- **Option A: shared link (default).** `DATASET_URL` in section 2 already points to the shared CICIoT2023 CSV zip. Nothing to change, provided the link is shared as "Anyone with the link".
- **Option B: your own copy.** Upload the dataset zip to Google Drive as `MyDrive/IoT_IDS/CICIoT2023_csv.zip` and set `DATASET_URL = ""` in section 2.

The zip must contain the CICIoT2023 per-capture folders (for example `Benign_Final`, `DDoS-...`) with their CSV files.

### 4. Run

1. Optional: set `FAST_MODE = True` in section 2 for a quick check run on small samples (outputs go to a separate `outputs_test` folder).
2. Choose **Runtime > Run all**.
3. When asked, allow access to Google Drive.

A full run takes several hours. Every finished step is saved to Drive, so if the session disconnects, reconnect and choose **Run all** again: it continues from where it stopped.

### 5. Outputs

| Location in Google Drive | Contents |
|---|---|
| `MyDrive/IoT_IDS/implementation/outputs/results/` | CSV and JSON results for E1 to E4 |
| `MyDrive/IoT_IDS/implementation/outputs/figures/` | Figures used in the report |
| `MyDrive/IoT_IDS/implementation/outputs/models/` | `ids_bundle.joblib` and `replay.csv` |
| `MyDrive/IoT_IDS/implementation/IoT_IDS_trained_model.zip` | Export for the local app (also downloaded by the browser) |

### Using a retrained model on Windows

The Colab export `ids_bundle.joblib` loads on Linux only. To use a new model locally, run this in a new Colab cell after training, then copy both files into this folder:

```python
import joblib
b = joblib.load(BUNDLE_FILE)
b.pop("model").save_model("xgb_model.ubj")
b["model_file"] = "xgb_model.ubj"
joblib.dump(b, "ids_bundle_portable.joblib", compress=3)
```

Download `xgb_model.ubj` and `ids_bundle_portable.joblib` from the Colab file panel, and copy `replay.csv` from the export zip.
