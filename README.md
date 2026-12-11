# EEM3146 Elektrik Piyasası — Akkuş RES GÖP Tahmin ve Teklif Sistemi

**Bandırma Onyedi Eylül Üniversitesi** — Elektrik-Elektronik Mühendisliği Bölümü  
**Ders:** EEM3146 Elektrik Piyasası (2026–2027 Güz Dönemi Ara Sınav Ödevi)  
**Hazırlayan:** Yusuf Hilmi Özgiray  

## Proje Özeti
Bu projede Ordu ili Akkuş ilçesinde işletmede olan **Akkuş RES (10 MWe / 12 MWm)** için Türkiye Gün Öncesi Elektrik Piyasası (GÖP) şartlarında gelir maksimizasyonu sağlayan bir üretim tahmin ve teklif optimizasyon sistemi geliştirilmiştir.

* **Veri Kaynağı:** EPİAŞ Şeffaflık Platformu (2024–2025 Gerçek Zamanlı Üretim ve 2025 PTF, SMF, PDF, NDF verileri)
* **Mevzuat Bazı:** 2025 yılı EPİAŞ uzlaştırma kuralları ve RES KÜPST düzenlemesi (%17 tolerans, %3 ceza katsayısı)
* **Yöntem:** GÖP D-1 12:30 kapanış kuralına uygun dinamik özellik mühendisliği, Aylık Genişleyen Yürüyen Pencere (*Walk-Forward*) ve `HistGradientBoostingRegressor` tabanlı **Quantile (q = 0,55)** teklif stratejisi.

## Dosya Yapısı
* `main.py`: Veri yükleme, özellik mühendisliği, yürüyen pencere ML eğitimi, kantil teklif optimizasyonu ve 2025 EPİAŞ gelir/ceza hesaplama kodu.
* `akkus_res_uretim_2024_2025.csv`: EPİAŞ'tan alınan 2024–2025 Akkuş RES saatlik gerçek zamanlı üretim veri seti (17.543 satır).
* `epias_2025_ptf_smf_pdf_ndf.csv`: EPİAŞ'tan alınan 2025 yılı saatlik PTF, SMF, PDF ve NDF piyasa fiyatları veri seti (8.760 satır).
* `2025_sonuc_ozeti.csv`: Tüm teklif stratejilerinin MAE, RMSE, KÜPST, Net Gelir ve Verimlilik sonuç tablosu.
* `requirements.txt`: Gerekli Python kütüphaneleri.

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
python main.py
```
