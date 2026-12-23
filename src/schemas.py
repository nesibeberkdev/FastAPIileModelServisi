from pydantic import BaseModel, Field


class IrisPredictionRequest(BaseModel):
    """Iris çiçeği için dört sayısal özellik girdisi."""

    sepal_length: float = Field(..., gt=0, le=20, description="Çanak yaprak uzunluğu (cm)", examples=[5.1])
    sepal_width: float = Field(..., gt=0, le=20, description="Çanak yaprak genişliği (cm)", examples=[3.5])
    petal_length: float = Field(..., gt=0, le=20, description="Taç yaprak uzunluğu (cm)", examples=[1.4])
    petal_width: float = Field(..., gt=0, le=20, description="Taç yaprak genişliği (cm)", examples=[0.2])


class IrisPredictionResponse(BaseModel):
    """Model tahmin çıktısı."""

    predicted_class_id: int = Field(..., ge=0, description="Tahmin edilen sınıf kimliği")
    predicted_class: str = Field(..., description="Tahmin edilen Iris sınıf adı")
    probabilities: dict[str, float] | None = Field(
        default=None, description="Sınıf olasılık dağılımı (destekleniyorsa)"
    )
