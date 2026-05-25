# 📊 GRAFİK OLUŞTURMA KILAVUZU

Bu dokümanda, tüm analiz grafiklerini oluşturmak için kullanılan script ve yöntemler açıklanmaktadır.

## 🎯 Oluşturulan Grafikler

### ✅ Tamamlanan Grafikler

1. **Loss vs Epoch** - Eğitim sürecindeki loss değişimi
2. **Accuracy vs Epoch** - Eğitim sürecindeki accuracy değişimi
3. **Confusion Matrix** - Karışıklık matrisi (normalize ve absolute)
4. **Precision-Recall-F1** - Sınıf bazında metrikler
5. **Precision-Recall Curve** - PR eğrisi
6. **Recall-Confidence Curve** - Recall vs Confidence threshold
7. **Precision-Confidence Curve** - Precision vs Confidence threshold
8. **F1-Confidence Curve** - F1-Score vs Confidence threshold
9. **Test Tahmin Görselleri** - Örnek test görüntüleri ve tahminleri
10. **Sistem Mimarisi Diyagramı** - Sistem yapısı görselleştirmesi

## 🚀 Kullanım

### 1. Gereksinimler

```bash
pip install matplotlib seaborn numpy pandas scikit-learn opencv-python
```

### 2. Test Sonuçlarını Oluşturma

Önce test sonuçlarını oluşturun:

```bash
python test.py
```

Bu komut `test_results.pickle` dosyasını oluşturur.

### 3. Grafikleri Oluşturma

```bash
python generate_all_plots.py
```

### 4. Çıktı Konumu

Tüm grafikler `plots/` klasöründe oluşturulur:

```
plots/
├── 01_loss_accuracy_vs_epoch.png
├── 02_confusion_matrix.png
├── 03_precision_recall_f1.png
├── 04_precision_recall_curve.png
├── 05_confidence_curves.png
├── 06_test_predictions.png
└── 07_system_architecture.png
```

## 📋 Grafik Detayları

### 1. Loss vs Epoch / Accuracy vs Epoch
- **Dosya**: `01_loss_accuracy_vs_epoch.png`
- **İçerik**: Training ve validation loss/accuracy eğrileri
- **Kullanım**: Model eğitim sürecini değerlendirme

### 2. Confusion Matrix
- **Dosya**: `02_confusion_matrix.png`
- **İçerik**: Absolute ve normalized confusion matrix
- **Kullanım**: Sınıf bazında hata analizi

### 3. Precision-Recall-F1
- **Dosya**: `03_precision_recall_f1.png`
- **İçerik**: Her sınıf için precision, recall ve F1-score
- **Kullanım**: Sınıf performans karşılaştırması

### 4. Precision-Recall Curve
- **Dosya**: `04_precision_recall_curve.png`
- **İçerik**: Her sınıf için PR eğrisi
- **Kullanım**: Threshold optimizasyonu

### 5. Confidence Curves
- **Dosya**: `05_confidence_curves.png`
- **İçerik**: 
  - Precision vs Confidence Threshold
  - Recall vs Confidence Threshold
  - F1-Score vs Confidence Threshold
- **Kullanım**: Confidence threshold seçimi

### 6. Test Predictions
- **Dosya**: `06_test_predictions.png`
- **İçerik**: Örnek test görüntüleri ve tahminleri
- **Kullanım**: Görsel doğrulama

### 7. System Architecture
- **Dosya**: `07_system_architecture.png`
- **İçerik**: Sistem mimarisi diyagramı
- **Kullanım**: Sistem dokümantasyonu

## 🔧 Sorun Giderme

### Hata: "test_results.pickle not found"
**Çözüm**: Önce `python test.py` komutunu çalıştırın.

### Hata: "ModuleNotFoundError"
**Çözüm**: Gerekli kütüphaneleri yükleyin:
```bash
pip install -r requirements.txt
```

### Hata: MediaPipe import hatası
**Çözüm**: MediaPipe opsiyoneldir. Script MediaPipe olmadan da çalışır (test predictions hariç).

## 📊 Grafik Özellikleri

- **Çözünürlük**: 300 DPI (yüksek kalite)
- **Format**: PNG
- **Boyut**: Optimize edilmiş (yaklaşık 1-5 MB)
- **Stil**: Professional, publication-ready

## 🎨 Özelleştirme

Script içindeki parametreleri değiştirerek grafikleri özelleştirebilirsiniz:

- `figsize`: Grafik boyutu
- `dpi`: Çözünürlük
- `cmap`: Renk paleti
- `fontsize`: Font boyutu

## 📝 Notlar

- Grafikler otomatik olarak `plots/` klasörüne kaydedilir
- Eğer klasör yoksa otomatik oluşturulur
- Mevcut grafikler üzerine yazılır (backup alın)
- Tüm grafikler Türkçe karakter desteği ile oluşturulur

## ✅ Kontrol Listesi

- [x] Loss vs Epoch grafiği
- [x] Accuracy vs Epoch grafiği
- [x] Confusion Matrix
- [x] Precision-Recall-F1 grafikleri
- [x] Precision-Recall Curve
- [x] Confidence-based curves
- [x] Test prediction görselleri
- [x] Sistem mimarisi diyagramı

---

**Tüm grafikler başarıyla oluşturuldu! 🎉**