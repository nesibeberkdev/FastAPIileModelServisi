from functools import lru_cache
import os
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.schemas import IrisPredictionRequest, IrisPredictionResponse

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "iris_model.joblib"
TARGET_NAMES = ["setosa", "versicolor", "virginica"]
FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

app = FastAPI(
    title="Iris Model Servisi",
    description="Joblib ile kaydedilmiş scikit-learn boru hattını sunan FastAPI uygulaması.",
    version="1.0.0",
)


def get_model_path() -> Path:
    """Ortam değişkeni varsa onu, yoksa varsayılan model yolunu döndürür."""
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        path = Path(env_path)
        return path if path.is_absolute() else BASE_DIR / path
    return DEFAULT_MODEL_PATH


@lru_cache(maxsize=1)
def load_model(model_path_str: str):
    """Eğitimli modeli önbellekten veya diskten yükler."""
    path = Path(model_path_str)
    if not path.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {path}")
    return joblib.load(path)


@app.get("/health")
def health_check():
    """Servis ve model dosyasının durumunu kontrol eder."""
    model_path = get_model_path()
    return {
        "status": "ok",
        "model_file": str(model_path.relative_to(BASE_DIR)) if model_path.is_relative_to(BASE_DIR) else str(model_path),
        "model_exists": model_path.exists(),
    }


@app.post("/predict", response_model=IrisPredictionResponse)
def predict(payload: IrisPredictionRequest) -> IrisPredictionResponse:
    """Doğrulanmış girdi özellikleri için Iris sınıf tahmini üretir."""
    model_path = get_model_path()
    try:
        model = load_model(str(model_path))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    features_df = pd.DataFrame(
        [
            [
                payload.sepal_length,
                payload.sepal_width,
                payload.petal_length,
                payload.petal_width,
            ]
        ],
        columns=FEATURE_COLUMNS,
    )

    pred_id = int(model.predict(features_df)[0])
    class_name = TARGET_NAMES[pred_id] if 0 <= pred_id < len(TARGET_NAMES) else str(pred_id)

    probs_dict: dict[str, float] | None = None
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(features_df)[0]
        probs_dict = {
            TARGET_NAMES[idx] if idx < len(TARGET_NAMES) else str(idx): round(float(prob), 4)
            for idx, prob in enumerate(raw_probs)
        }

    return IrisPredictionResponse(
        predicted_class_id=pred_id,
        predicted_class=class_name,
        probabilities=probs_dict,
    )
