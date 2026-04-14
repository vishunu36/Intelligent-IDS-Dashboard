# adml.py
import joblib
import numpy as np
import warnings
warnings.filterwarnings('ignore')


class AdvancedIDSModel:
    """
    Advanced IDS using direct ensemble voting from pre-trained models.
    """

    def __init__(self):
        # Load encoder
        self.label_encoder = joblib.load("../models/label_encoder.pkl")

        # No scaler (we removed it earlier)
        self.scaler = None

        # Load models
        self.models = {
            'random_forest': joblib.load("../models/random_forest.pkl"),
            'mlp': joblib.load("../models/mlp_classifier.pkl"),
            'xgb': joblib.load("../models/xgb_model.pkl"),
            'lgb': joblib.load("../models/lgb_model.pkl"),
            'cat': joblib.load("../models/catboost_model.pkl")
        }

    def predict(self, X):
        # No scaling
        X_scaled = X

        preds = []
        for name, model in self.models.items():
            pred = model.predict(X_scaled)
            preds.append(int(pred[0]))

        # Majority voting
        counts = np.bincount(preds)
        final_pred = np.argmax(counts)

        return self.label_encoder.inverse_transform([final_pred])