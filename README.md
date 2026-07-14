# Car Price Predictor

A Streamlit app for estimating used car sell prices from your dataset. The app uses preprocessing, categorical encoding, and a trained `RandomForestRegressor` pipeline.

## Repository

- GitHub: https://github.com/emmagbest/car-price-predictor

## Features

- Clean, colorful Streamlit UI
- Table-style input layout
- Categorical and numeric feature preprocessing
- Real-time price prediction
- Local model training via `train_model.py`

## Setup

1. Activate the virtual environment:

```powershell
. .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

3. Train the model:

```powershell
.venv\Scripts\python train_model.py
```

4. Run the app:

```powershell
.venv\Scripts\streamlit run app.py --server.port 8501
```

5. Open the app in your browser:

- `http://localhost:8501`

## Notes

- The `models/` folder is excluded from Git and generated locally.
- If you change the CSV dataset, rerun `train_model.py` before using the app.
- Use the GitHub repo link above to view code, share the project, or add collaborators.

## Deploy to Streamlit Community Cloud

1. Push the repo to GitHub (already done):

```powershell
git push origin main
```

2. Go to https://share.streamlit.io and log in with GitHub.
3. Click **New app** and select:
   - Owner: `emmagbest`
   - Repository: `car-price-predictor`
   - Branch: `main`
   - File path: `app.py`
4. Click **Deploy**.

Streamlit Cloud will install dependencies from `requirements.txt`, use `.streamlit/config.toml`, and launch your app automatically.
