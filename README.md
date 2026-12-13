# Urban Heat AI

**Machine Learning-Based Urban Heat Island Prediction and Interactive What-If Simulation System**

A student prototype built with Python, pandas, scikit-learn, Random Forest Regression, and Streamlit.

> **Data note:** `data/uhi_dataset.csv` is a synthetic 5,000-row dataset created from predefined environmental relationships and random variation. It is not satellite-measured or field-measured data. The reported model scores describe performance on this synthetic dataset only.

## Files

- `app.py` — Streamlit dashboard, prediction panel, EDA charts, and What-If simulator.
- `main.py` — optional convenience launcher for the Streamlit app.
- `train_model.py` — trains and evaluates the Random Forest pipeline, then saves model artifacts.
- `requirements.txt` — required Python packages.
- `data/uhi_dataset.csv` — synthetic dataset used by the app and training script.
- `data/original_500_row_dataset.csv` — original 500-row reference dataset; not used by the model because it has no UHI target.
- `artifacts/uhi_model.joblib` — trained model pipeline (recreated by `train_model.py`).
- `artifacts/model_metrics.json` — evaluation metrics and feature importance (recreated by `train_model.py`).

## Run in VS Code (recommended)

1. Extract the ZIP and open the `Urban_Heat_AI_Project` folder in VS Code.
2. Open a terminal in that folder.
3. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   ```

   On Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt and run `.venv\\Scripts\\activate.bat`, or use `python -m pip` without activating.
4. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```
5. Train/rebuild model artifacts:

   ```bash
   python train_model.py
   ```
6. Launch the dashboard:

   ```bash
   python -m streamlit run app.py
   ```

   Then open the local URL Streamlit prints (normally `http://localhost:8501`).

## Run in Google Colab

1. Upload and extract `Urban_Heat_AI_Project.zip` in Colab (or upload the project files into the same folder).
2. Change to the extracted project folder. For example:

   ```python
   %cd /content/Urban_Heat_AI_Project
   !pip install -q -r requirements.txt
   !python train_model.py
   ```
3. Start Streamlit in the background and check it locally:

   ```python
   !nohup python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 > /content/streamlit.log 2>&1 &
   import time, requests
   time.sleep(5)
   print(requests.get("http://127.0.0.1:8501", timeout=10).status_code)
   ```
4. To expose it temporarily, install/run Cloudflare Tunnel in a separate cell. The tunnel cell must remain running:

   ```python
   !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared
   !chmod +x /content/cloudflared
   !/content/cloudflared tunnel --url http://127.0.0.1:8501
   ```

   Open the `trycloudflare.com` URL printed by the tunnel. Temporary links stop working when the runtime/tunnel stops.

## Model target and inputs

- Target: `UHI Intensity (°C)`.
- Inputs: Elevation, Land Cover, Energy Consumption, Urban Greenness Ratio, Wind Speed, and Albedo.
- `Temperature (°C)` and `Health Impact` are excluded because the target is derived from the synthetic temperature formulation and health impact is downstream. This reduces direct target leakage.

## Interpreting the dashboard

The What-If simulator changes input values and passes the new scenario through the same trained ML model. The displayed difference is a comparison of model predictions, not a causal estimate of the real-world cooling effect of a policy. The low/moderate/high bands are illustrative categories, not official thresholds.
