from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_health_endpoint():
    """Sağlık kontrolü uç noktasının 200 ve beklenen alanları döndürdüğünü doğrular."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_exists" in data


def test_predict_valid_payload():
    """Geçerli Iris özellikleriyle tahmin uç noktasının anlamlı yanıt döndürdüğünü doğrular."""
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["predicted_class_id"], int)
    assert data["predicted_class"] in {"setosa", "versicolor", "virginica"}
    if data["probabilities"] is not None:
        assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-2


def test_predict_invalid_payload_returns_422():
    """Aralık dışı veya eksik özelliklerde Pydantic doğrulamasının 422 döndürdüğünü doğrular."""
    invalid_payload = {
        "sepal_length": -1.5,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
