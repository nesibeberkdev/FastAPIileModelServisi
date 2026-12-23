# FastAPI ile Iris Model Servisi

Bu proje, scikit-learn ile egitilmis olcekleme + KNN (StandardScaler + KNeighborsClassifier) boru hattini joblib ile kaydedip FastAPI uzerinden /health ve /predict uc noktalariyla sunan moduler bir model servisidir.

## Veri Kaynagi
- Veri Seti: scikit-learn icindeki Iris veri seti (150 ornek, 4 sayisal ozellik, 3 sinif: setosa, versicolor, virginica).
- Baglanti / Kaynak: https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html

## Klasor Yapisi
- src/train.py: Veri bolme, StandardScaler + KNN egitim/capraz dogrulama, model kaydi ve metrik/grafik uretimi.
- src/schemas.py: Istek ve yanit icin Pydantic dogrulama semalari.
- src/main.py: /health ve /predict uc noktalarini barindiran FastAPI uygulamasi.
- tests/test_api.py: TestClient ve pytest ile uc nokta ve dogrulama testleri.
- models/iris_model.joblib: Egitilmis model boru hatti.
- outputs/: metrics_table.csv, metrics.json, confusion_matrix.png, sample_predictions.json ve test_report.txt.

## Calistirma Adimlari
1. Bagimliliklari kurun: pip install -r requirements.txt
2. Modeli egitin ve cikti dosyalarini uretin: python src/train.py
3. API sunucusunu baslatin: uvicorn src.main:app --reload
4. Otomatik testleri calistirin: PYTHONPATH=. pytest -v tests/test_api.py

## Ornek Istek ve Yanit (/predict)
Istek (POST /predict): {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
Yanit (200 OK): {"predicted_class_id": 0, "predicted_class": "setosa", "probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}}

## Degerlendirme Ciktilari
- Metrik tablosu: outputs/metrics_table.csv (ayrinti icin outputs/metrics.json)
- Karisiklik matrisi grafigi: outputs/confusion_matrix.png
