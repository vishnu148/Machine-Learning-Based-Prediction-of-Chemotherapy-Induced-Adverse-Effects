import pandas as pd
from src.preprocess import load_and_preprocess
from src.train import train_models
from src.evaluate import evaluate_models

TRAIN_PATH = "data/final_multioutput_dataset_3000 (1).csv"
REAL_PATH = "validation/clean_validation_dataset.csv"

# Load data, extract features to match Real Dataset, and separate train/val synthetically
X_train, X_val, y_train, y_val, X_real, df_real_raw, scaler = load_and_preprocess(TRAIN_PATH, REAL_PATH)

# Train on 80% synthetic, validate on 20% synthetic for early stopping
models = train_models(X_train, y_train, X_val, y_val)

import os
import joblib

# Export models and scaler to disk for Web App inference
os.makedirs("saved_models", exist_ok=True)
joblib.dump(scaler, "saved_models/scaler.pkl")

TARGET_NAMES = ["Fatigue", "Pain", "Insomnia", "Appetite_Loss"]
for i, model in enumerate(models):
    model.save_model(f"saved_models/{TARGET_NAMES[i]}_model")

print("Models properly saved for Web Application inference!")

# Evaluate and plot on the 20% synthetic validation set
evaluate_models(models, X_val, y_val)

# Predict on the new Real Dataset
predictions = {}
for i, model in enumerate(models):
    preds = model.predict(X_real)
    predictions[TARGET_NAMES[i] + "_Prediction"] = preds

df_preds = pd.DataFrame(predictions)
df_final = pd.concat([df_real_raw.reset_index(drop=True), df_preds], axis=1)

import os
os.makedirs("results", exist_ok=True)
df_final.to_csv("results/real_world_predictions.csv", index=False)
print("\nSaved real-world predictions to results/real_world_predictions.csv")
