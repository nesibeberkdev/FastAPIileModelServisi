# Proje Gelistirme Notlari (NOTLAR.md)

- Calisma Ortami: Yerel Windows ortaminda karsilasilan DLL / Uygulama Denetimi (_random) yukleme engeli nedeniyle gelistirme ve calistirma adimlari Google Colab uzerinde temiz bir yapiyla surduruldu.
- Model ve On Isleme: KNN mesafe hesabinin ozellik olceklerinden etkilenmemesi icin StandardScaler ve KNeighborsClassifier ayni Pipeline icinde birlestirildi; sinif dengesini korumak icin stratify=y ve 5-kat StratifiedKFold capraz dogrulama kullanildi.
- API ve Dogrulama: Girdi alanlari Pydantic ile sinirlandi (gt=0, le=20), model lru_cache ile onbellekten yuklenerek her istekte diskten yeniden okunmasinin onune gecildi.
- Git ve Teslim Hatirlatmalari: En az 5 commit ve en az 2 farkli gune yayilan kayit duzeni korunmali; teslim paketi ve PDF rapor kurallara uygun sekilde hazirlanmalidir.
