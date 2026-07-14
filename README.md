# Car Price Predictor

This workspace contains a simple ML pipeline and a Streamlit app to predict car sell prices from `carprices.csv`.

Quick steps:

1. Create and activate the venv (already done previously):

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

4. Run the Streamlit app and open the link shown (usually `http://localhost:8501`):

```powershell
.venv\Scripts\streamlit run app.py --server.port 8501
```
