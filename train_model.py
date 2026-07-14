import json
import os
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib


def main():
    df = pd.read_csv('carprices.csv')

    # target
    target_col = 'Sell Price($)'
    df = df.dropna(subset=[target_col])

    # define columns
    numeric_cols = ['Age(yrs)', 'Mileage', 'Engine Size(L)', 'Horsepower', 'Doors', 'Seats', 'Accidents', 'Fuel Economy(mpg)']
    categorical_cols = [c for c in df.columns if c not in numeric_cols + [target_col]]

    X = df[categorical_cols + numeric_cols]
    y = df[target_col]

    # preprocessing
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='__missing__')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        sparse_threshold=0
    )

    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])

    print('Fitting model...')
    model.fit(X, y)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, os.path.join('models', 'car_price_pipeline.pkl'))
    print('Saved pipeline to models/car_price_pipeline.pkl')

    # save feature info for the Streamlit app
    feature_info = {}
    for col in categorical_cols:
        feature_info[col] = {
            'values': sorted(list(df[col].dropna().unique()))
        }
    for col in numeric_cols:
        feature_info[col] = {
            'min': float(df[col].min()),
            'max': float(df[col].max()),
            'median': float(df[col].median())
        }

    with open(os.path.join('models', 'feature_info.json'), 'w', encoding='utf-8') as f:
        json.dump(feature_info, f, indent=2)
    print('Saved feature info to models/feature_info.json')


if __name__ == '__main__':
    main()
