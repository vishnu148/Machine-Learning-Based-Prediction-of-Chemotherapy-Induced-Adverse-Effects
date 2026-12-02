import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

TARGETS = [
    "Fatigue_Level",
    "Pain_Level",
    "Insomnia_Level",
    "Appetite_Loss_Level"
]

def load_and_preprocess(train_path, test_path):
    df_synth = pd.read_csv(train_path).dropna()
    df_real = pd.read_csv(test_path).dropna()

    # Features must match real dataset exactly (since it will be evaluated on it)
    features = list(df_real.columns)
    if "Patient_ID" in features:
        features.remove("Patient_ID")

    X_synth = df_synth[features]
    y_synth = df_synth[TARGETS]
    
    # 💥 Binarize: 1 is no side effects (0), 2-4 is side effects (1)
    y_synth = (y_synth > 1).astype(int)
    
    X_real = df_real[features]

    X_synth = pd.get_dummies(X_synth)
    X_real = pd.get_dummies(X_real)
    X_synth, X_real = X_synth.align(X_real, join='left', axis=1, fill_value=0)

    # 💥 Split data BEFORE scaling to strictly prevent any data leakage
    X_train, X_val, y_train, y_val = train_test_split(
        X_synth, y_synth.values, test_size=0.2, random_state=42
    )

    # 💥 Fit scaler natively on X_train only, then transform val and real sets
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_real_scaled = scaler.transform(X_real)

    return X_train_scaled, X_val_scaled, y_train, y_val, X_real_scaled, df_real, scaler
