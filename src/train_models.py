from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import unique_labels

import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import joblib
import os

from data_utils import load_and_preprocess_data

# ✅ Ensure models folder exists
os.makedirs("models", exist_ok=True)


def evaluate_model(model, X_test, y_test, model_name, encoder):
    y_pred = model.predict(X_test)

    print(f"\n📊 Performance Metrics for {model_name}:")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


# -------------------------------
# 📥 Load and preprocess data
# -------------------------------
X_scaled, y, feature_names = load_and_preprocess_data("data/CICIDS2017_sample.csv")

# Save feature names
joblib.dump(feature_names, "models/feature_names.pkl")

# Create and save encoder
encoder = LabelEncoder()
encoder.fit(y)
joblib.dump(encoder, "models/label_encoder.pkl")


# -------------------------------
# 🔀 Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


# -------------------------------
# 🌲 Random Forest
# -------------------------------
rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(X_train, y_train)
joblib.dump(rf, "models/random_forest.pkl")
evaluate_model(rf, X_test, y_test, "Random Forest", encoder)


# -------------------------------
# 🧠 MLP (Suspicious Only)
# -------------------------------
benign_label = encoder.transform([0])[0] if 0 in y else 0

X_suspicious = X_train[y_train != benign_label]
y_suspicious = y_train[y_train != benign_label]

mlp = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=200, random_state=42)
mlp.fit(X_suspicious, y_suspicious)
joblib.dump(mlp, "models/mlp_classifier.pkl")

X_suspicious_test = X_test[y_test != benign_label]
y_suspicious_test = y_test[y_test != benign_label]

if len(y_suspicious_test) > 0:
    evaluate_model(mlp, X_suspicious_test, y_suspicious_test, "MLP (Suspicious Only)", encoder)


# -------------------------------
# ⚡ XGBoost
# -------------------------------
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
xgb_model.fit(X_train, y_train)
joblib.dump(xgb_model, "models/xgb_model.pkl")
evaluate_model(xgb_model, X_test, y_test, "XGBoost", encoder)


# -------------------------------
# 🚀 LightGBM
# -------------------------------
lgb_model = lgb.LGBMClassifier()
lgb_model.fit(X_train, y_train)
joblib.dump(lgb_model, "models/lgb_model.pkl")
evaluate_model(lgb_model, X_test, y_test, "LightGBM", encoder)


# -------------------------------
# 🐱 CatBoost
# -------------------------------
cat_model = cb.CatBoostClassifier(iterations=100, verbose=0)
cat_model.fit(X_train, y_train)
joblib.dump(cat_model, "models/catboost_model.pkl")
evaluate_model(cat_model, X_test, y_test, "CatBoost", encoder)


print("\n✅ All models trained & saved successfully in 'models/' folder.")