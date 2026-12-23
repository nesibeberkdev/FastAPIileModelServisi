from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_and_split_data(test_size: float = 0.2, random_state: int = 42):
    """Iris veri setini yükler ve sınıf dengesini koruyarak eğitim/test böler."""
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="target")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, list(iris.target_names)


def train_and_evaluate_model(
    X_train, X_test, y_train, y_test, target_names: list[str], n_neighbors: int = 5
):
    """StandardScaler + KNN pipeline eğitir; CV ve test metriklerini hesaplar."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=n_neighbors)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    metrics_df = pd.DataFrame(
        [
            {"metric": "accuracy", "value": round(float(accuracy_score(y_test, y_pred)), 4)},
            {
                "metric": "precision_macro",
                "value": round(
                    float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
                    4,
                ),
            },
            {
                "metric": "recall_macro",
                "value": round(
                    float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
                    4,
                ),
            },
            {
                "metric": "f1_macro",
                "value": round(
                    float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
                    4,
                ),
            },
            {"metric": "cv_5fold_f1_macro_mean", "value": round(float(cv_scores.mean()), 4)},
            {"metric": "cv_5fold_f1_macro_std", "value": round(float(cv_scores.std()), 4)},
        ]
    )

    report_dict = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0
    )

    summary = {
        "model": f"StandardScaler + KNeighborsClassifier(n_neighbors={n_neighbors})",
        "dataset": "scikit-learn load_iris (150 samples, 4 features, 3 classes)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "target_names": target_names,
        "metrics": metrics_df.to_dict(orient="records"),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }
    return pipeline, metrics_df, cm, summary


def save_training_artifacts(
    pipeline,
    metrics_df: pd.DataFrame,
    cm,
    summary: dict,
    target_names: list[str],
    base_dir: Path,
):
    """Modeli ve değerlendirme çıktılarını models/ ile outputs/ klasörüne kaydeder."""
    models_dir = base_dir / "models"
    outputs_dir = base_dir / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, models_dir / "iris_model.joblib")
    metrics_df.to_csv(outputs_dir / "metrics_table.csv", index=False)

    with open(outputs_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(target_names)))
    ax.set_yticks(range(len(target_names)))
    ax.set_xticklabels(target_names, rotation=20, ha="right")
    ax.set_yticklabels(target_names)
    ax.set_xlabel("Tahmin Edilen Sınıf")
    ax.set_ylabel("Gerçek Sınıf")
    ax.set_title("Karışıklık Matrisi (Test Seti)")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(outputs_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    """Eğitim boru hattını uçtan uca çalıştırır."""
    base_dir = Path(__file__).resolve().parent.parent
    X_train, X_test, y_train, y_test, target_names = load_and_split_data()
    pipeline, metrics_df, cm, summary = train_and_evaluate_model(
        X_train, X_test, y_train, y_test, target_names
    )
    save_training_artifacts(pipeline, metrics_df, cm, summary, target_names, base_dir)
    print("Eğitim tamamlandı.")


if __name__ == "__main__":
    main()
