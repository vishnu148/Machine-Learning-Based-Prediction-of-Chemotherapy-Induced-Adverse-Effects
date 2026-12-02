from sklearn.metrics import classification_report, accuracy_score
from plots import (
    plot_final_confusion,
    plot_final_roc,
    plot_training_validation_accuracy,
    plot_training_validation_loss,
    plot_kappa
)

TARGET_NAMES = [
    "Fatigue",
    "Pain",
    "Insomnia",
    "Appetite_Loss"
]

def evaluate_models(models, X_test, y_test):

    accuracies = []

    for i, model in enumerate(models):

        preds = model.predict(X_test)

        print(f"\nFinal Validation Results for {TARGET_NAMES[i]}")
        print("-" * 50)
        try:
            print(classification_report(y_test[:, i], preds))
        except Exception as e:
            print(e)

        acc = accuracy_score(y_test[:, i], preds)
        accuracies.append(acc)

    print("\nOverall Accuracy (Average) on Validation:",
          sum(accuracies) / len(accuracies))

    # 📊 PLOTS
    plot_final_confusion(models, X_test, y_test)
    plot_final_roc(models, X_test, y_test)
    plot_training_validation_accuracy()
    plot_training_validation_loss()
    plot_kappa(models, X_test, y_test)
