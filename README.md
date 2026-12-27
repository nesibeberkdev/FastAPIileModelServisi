# FastAPI ile Iris Model Servisi

## Problem Tanımı
Makine öğrenmesi modelleri genellikle yalnızca geliştirme ortamlarında (örneğin Jupyter Notebook veya Google Colab) eğitilip test edilir; bu durum modellerin diğer uygulamalar tarafından kullanılmasını zorlaştırır. Bu projenin amacı, `scikit-learn` ile eğitilmiş ölçekleme + KNN (`StandardScaler` + `KNeighborsClassifier`) boru hattını `joblib` ile kaydedip FastAPI üzerinden `/health` ve `/predict` uç noktalarıyla sunarak, model eğitimini API sunumundan ayırmak ve dış sistemlerin standart JSON istekleriyle anlık tahmin alabilmesini sağlamaktır.

## Veri Kaynagi + Baglanti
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

## Sınırlılıklar
1.Veri seti kapsamı ve genelleme sınırı: Model küçük ve dengeli bir klasik veri setiyle (Iris) eğitildiği için gerçek dünyadaki gürültülü, eksik veya sınıf dengesizliği içeren verilerde aynı doğruluğu korumayabilir.

2.İstek tipi ve ölçeklenebilirlik: Servis temel olarak tekil ve senkron tahmin akışına odaklandığından toplu (batch) tahmin, kuyruklama veya yüksek eşzamanlı trafik altında gecikme artışı yaşanabilir.

3.Kimlik doğrulama ve erişim kontrolü: Yerel/test odaklı kurguda API anahtarı, rol tabanlı yetkilendirme veya hız sınırlama (rate limiting) katmanı bulunmadığı için doğrudan açık ağa alınmaya uygun değildir.

4.Model yaşam döngüsü ve izleme: Eğitim (src/train.py) ve servis (src/main.py) ayrımı bulunsa da veri kayması (data drift) takibi, otomatik yeniden eğitim ve merkezi loglama/metrik toplama mekanizmaları yoktur.

5.Ortam ve paketleme bağımlılığı: Dağıtım akışı ağırlıklı olarak Python/Colab ve requirements.txt üzerinden ilerlediği için konteynerleştirme (örneğin Docker) veya sürüm sabitlenmiş CI/CD adımları olmadan farklı makinelerde ortam farkları görülebilir.
