# Proje Geliştirme Notları (NOTLAR.md)

## Genel Mimari ve Çalışma Kararları
* **Çalışma Ortamı:** Yerel Windows ortamında karşılaşılan DLL / Uygulama Denetimi (`_random`) yükleme engeli nedeniyle geliştirme ve çalıştırma adımlarını Google Colab üzerinde temiz bir yapıyla sürdürdüm.
* **Model ve Ön İşleme:** KNN mesafe hesabının özellik ölçeklerinden etkilenmemesi için `StandardScaler` ve `KNeighborsClassifier` aynı `Pipeline` içinde birleştirildi; sınıf dengesini korumak için `stratify=y` ve 5-kat `StratifiedKFold` çapraz doğrulama kullandım.
* **API ve Doğrulama:** Girdi alanları Pydantic ile sınırlandı (`gt=0`, `le=20`), model `lru_cache` ile önbellekten yüklenerek her istekte diskten yeniden okunmasının önüne geçtim.

---

## Karşılaşılan Sorunlar ve Çözüm Süreci

### 1. Git ve GitHub Push Sürecinde Geçmiş Uyuşmazlığı
* **Neyi denedim?**
  Colab üzerindeki yerel çalışma klasöründe (`fastapi_model_servisi`) model eğitim, API ve test commit'lerini aldıktan sonra GitHub'daki `main` dalına doğrudan `git push` yapmayı denedim.
* **Ne yanlış gitti?**
  GitHub web arayüzünden `README.md` dosyasını güncelleyip ayrı bir commit attığım için uzak depo (`origin/main`) ile Colab'daki yerel geçmiş birbirinden ayrıldı. Bu nedenle `non-fast-forward`, `git pull --rebase` sırasında `test: add pytest suite for health and predict` commit'inde çakışma (`conflict`) ve ardından `fatal: refusing to merge unrelated histories` hataları aldım. Ayrıca remote URL'den token temizlendikten sonra kimlik doğrulama olmadığı için `could not read Username for 'https://github.com'` hatasıyla karşılaştım.
* **Çözüm olarak ne yaptım?**
  * Yarım kalan rebase işlemini `git rebase --abort` ile güvenli şekilde iptal edip veri kaybını önledim.
  * Eski klasörde birleştirme döngüsüne girmek yerine `git clone` ile GitHub'daki güncel `main` dalını `/content/fastapi_model_servisi_clean` adlı temiz bir klasöre indirdim.
  * Kimlik doğrulama için yalnızca tek depo (`FastAPIileModelServisi`) yetkili Fine-grained Personal Access Token (PAT) kullandım ve işlem bittikten sonra `git remote set-url origin` komutuyla URL'deki token'ı temizleyip güvenliği doğruladım.
  * Tüm çıktıları (`outputs/`) ve otomatik testleri (`PYTHONPATH=. pytest -v tests/test_api.py` → `3 passed`) bu temiz ortamda çalıştırarak doğruladım.

### 2. Model Performansı ve Sınıflar Arası Karışıklık
* **Neyi denedim?**
  Iris veri seti üzerinde `StandardScaler` ve `KNN` boru hattını (`src/train.py`) eğitip test setinde değerlendirdim.
* **Ne yanlış gitti?**
  Test setindeki 30 örnekten 28'i doğru sınıflandırıldı (**Accuracy ≈ %93,33**); `setosa` (10/10) ve `versicolor` (10/10) tamamen doğru tahmin edilirken, 2 adet `virginica` örneği yanlışlıkla `versicolor` olarak sınıflandırıldı.
* **Çözüm olarak ne yaptım?**
  Karışıklık matrisini (`outputs/confusion_matrix.png`) ve metrik raporlarını (`outputs/metrics_table.csv`, `outputs/metrics.json`) kaydederek `README.md` içerisine bu bulguları ve sınırlılıkları (küçük veri seti, `versicolor`–`virginica` örtüşmesi, gerçek dünya verisiyle genelleme sınırı) açıkça ekledim.

### 3. Dokümantasyon ve Akış Şeması Düzenlemeleri
* **Neyi denedim?**
  Proje mimarisini özetlemek için Python (`matplotlib`) ile otomatik bir akış şeması (`akis_semasi.png`) oluşturdum.
* **Ne yanlış gitti?**
  İlk sürümde özellikle alt kısımdaki test kutusu (`tests/test_api.py`) metni kutu sınırlarından taştı ve ok/etiket yerleşimlerinde çakışmalar oluştu.
* **Çözüm olarak ne yaptım?**
  Akış şemasını 3 net katmana (Eğitim/Offline, FastAPI Servisi/Online, Pytest Doğrulama) ayırıp kutu boyutlarını, yazı yerleşimlerini ve ok etiketlerini yeniden düzenleyerek taşmasız, okunaklı nihai görseli oluşturdum.
