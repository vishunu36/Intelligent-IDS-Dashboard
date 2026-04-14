import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

def load_and_preprocess_data(csv_file="CICIDS2017_sample.csv"):
    df = pd.read_csv(csv_file)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    labels = df['Label']
    df_numeric = df.select_dtypes(include=[np.number])

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    joblib.dump(encoder, "label_encoder.pkl")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_numeric.values)
    joblib.dump(scaler, "scaler.pkl")

    feature_names = df_numeric.columns.tolist()
    joblib.dump(feature_names, "feature_names.pkl")

    return X_scaled, y, feature_names