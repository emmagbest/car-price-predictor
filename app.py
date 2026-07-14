import json
import pandas as pd
import streamlit as st
import joblib


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load('models/car_price_pipeline.pkl')
    with open('models/feature_info.json', 'r', encoding='utf-8') as f:
        feature_info = json.load(f)
    return pipeline, feature_info


pipeline, feature_info = load_artifacts()

st.set_page_config(
    page_title='Car Price Predictor',
    page_icon='🚗',
    layout='wide',
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #1b2b47, #0f1626 45%);
            color: #f6f9ff;
        }
        .main .block-container {
            padding-top: 18px;
            padding-bottom: 18px;
        }
        .header-box {
            background: rgba(255,255,255,0.08);
            border-radius: 24px;
            padding: 26px;
            box-shadow: 0 30px 70px rgba(0, 0, 0, 0.35);
            margin-bottom: 20px;
            border: 1px solid rgba(255,255,255,0.12);
        }
        .section-box {
            background: rgba(255,255,255,0.07);
            border-radius: 22px;
            padding: 20px;
            margin-bottom: 18px;
            border: 1px solid rgba(255,255,255,0.12);
        }
        .section-box h2,
        .section-box h3 {
            color: #eef7ff;
        }
        .table-card {
            background: rgba(255,255,255,0.05);
            border-radius: 22px;
            padding: 20px;
            box-shadow: inset 0 0 0 1px rgba(255,255,255,0.08);
            margin-bottom: 18px;
        }
        .prediction-box {
            background: linear-gradient(135deg, #63e2ff, #1d7eea);
            border-radius: 22px;
            padding: 22px;
            color: #02131d;
            font-size: 1.7rem;
            font-weight: 800;
            text-align: center;
            margin: 18px 0;
            border: 1px solid rgba(255,255,255,0.25);
        }
        .stButton>button {
            background: linear-gradient(135deg, #f5a623, #ff5c8a);
            color: white;
            border-radius: 12px;
            height: 48px;
            font-weight: 700;
            border: none;
        }
        .stButton>button:hover {
            background: linear-gradient(135deg, #ffab4c, #ff7db0);
        }
        .stSidebar {
            background: linear-gradient(180deg, rgba(16,24,40,0.98), rgba(36,52,77,0.98));
            border-radius: 24px;
            padding: 20px;
        }
        .sidebar .block-container {
            padding-top: 20px;
        }
        .css-1d391kg p {
            color: #d8e6ff;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown('# Quick Info')
st.sidebar.markdown(
    'Choose the vehicle features below, then click **Predict** to get the estimated sell price.')
st.sidebar.markdown('---')
st.sidebar.markdown('### App Features')
st.sidebar.markdown('- Colorful responsive layout')
st.sidebar.markdown('- Grouped inputs in a polished card')
st.sidebar.markdown('- Prediction result shown in a stylized banner')
st.sidebar.markdown('- Input summary displayed as a table')

st.markdown(
    """
    <div class='header-box'>
        <h1>Car Price Predictor</h1>
        <p style='font-size:1.05rem; color:#d8e8ff; margin-top: 8px;'>Fill the table-style inputs and let the model estimate the market price.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

categorical_fields = [
    'Brand', 'Model', 'Body Type', 'Fuel Type', 'Transmission', 'Color',
    'City', 'Owner Type', 'Service History', 'Insurance'
]
numeric_fields = [
    'Age(yrs)', 'Mileage', 'Engine Size(L)', 'Horsepower',
    'Doors', 'Seats', 'Accidents', 'Fuel Economy(mpg)'
]

inputs = {}

with st.container():
    input_col, preview_col = st.columns([2.2, 1])

    with input_col:
        st.markdown("<div class='section-box'><h2>Vehicle information</h2></div>", unsafe_allow_html=True)
        for col in categorical_fields:
            info = feature_info[col]
            options = info['values']
            row_label, row_input = st.columns([1, 2])
            row_label.markdown(f'**{col}**')
            with row_input:
                inputs[col] = st.selectbox('', options, key=f'select_{col}')

        st.markdown("<div class='section-box'><h2>Performance & condition</h2></div>", unsafe_allow_html=True)
        for col in numeric_fields:
            info = feature_info[col]
            mn, mx, md = info['min'], info['max'], info['median']
            row_label, row_input = st.columns([1, 2])
            row_label.markdown(f'**{col}**')
            with row_input:
                if col in ['Doors', 'Seats', 'Accidents']:
                    inputs[col] = st.number_input(
                        '',
                        value=int(md),
                        min_value=int(mn),
                        max_value=int(mx),
                        step=1,
                        format='%d',
                        key=f'num_{col}'
                    )
                else:
                    inputs[col] = st.number_input(
                        '',
                        value=float(md),
                        min_value=float(mn),
                        max_value=float(mx),
                        step=0.1,
                        format='%.2f',
                        key=f'num_{col}'
                    )

    with preview_col:
        st.markdown("<div class='section-box'><h2>Preview panel</h2></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='table-card'><h3>Current selection</h3><p style='color:#d2e4ff;'>The final estimated price appears once you click Predict.</p></div>",
            unsafe_allow_html=True,
        )
        st.write('Adjust values and compare results quickly.')
        prediction_container = st.empty()
        summary_container = st.empty()

if st.button('Predict'):
    row = pd.DataFrame([inputs])
    pred = pipeline.predict(row)[0]
    prediction_container.markdown(
        f"<div class='prediction-box'>Predicted Sell Price: ${pred:,.2f}</div>",
        unsafe_allow_html=True,
    )
    summary = pd.DataFrame(list(inputs.items()), columns=['Feature', 'Value'])
    summary_container.markdown("<div class='section-box'><h3>Input summary table</h3></div>", unsafe_allow_html=True)
    summary_container.table(summary)
    st.markdown(
        "<div class='section-box'><h3>Prediction notes</h3><p style='color:#d7e8ff;'>The model preprocesses categorical data, handles missing values, and scales numeric inputs for accurate predictions.</p></div>",
        unsafe_allow_html=True,
    )
