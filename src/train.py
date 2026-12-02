from src.model import build_model

TARGET_NAMES = [
    "Fatigue_Level",
    "Pain_Level",
    "Insomnia_Level",
    "Appetite_Loss_Level"
]

def train_models(X_train, y_train, X_val, y_val):

    models = []

    for i in range(y_train.shape[1]):
        print(f"\nTraining model for {TARGET_NAMES[i]}")

        model = build_model()

        model.fit(
            X_train,
            y_train[:, i],
            eval_set=[(X_train, y_train[:, i]), (X_val, y_val[:, i])],
            eval_name=['train', 'val'],
            eval_metric=['auc', 'accuracy'],
            max_epochs=100,
            patience=20,
            batch_size=64,
            virtual_batch_size=32,
        )

        # ✅ Save training history
        model.history = model.history

        models.append(model)

    return models
