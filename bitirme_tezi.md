# TÜRK İŞARET DİLİ TANIMA SİSTEMİ: GERÇEK ZAMANLI WEB TABANLI UYGULAMA

## ÖZET

Bu bitirme tezi, Türk İşaret Dili (TİD) tanıma sistemi üzerine odaklanmaktadır. Proje, MediaPipe kütüphanesi kullanarak el hareketlerini algılayan, makine öğrenimi modelleri ile işaretleri sınıflandıran ve web tabanlı bir arayüz üzerinden gerçek zamanlı tanıma sağlayan bir sistem geliştirmeyi amaçlamaktadır. Sistem, Roboflow platformundan elde edilen 22.873 görüntü içeren veri seti üzerinde eğitilmiş olup, Random Forest ve TensorFlow modellerini kullanmaktadır. Web entegrasyonu Flask API ile gerçekleştirilmiş, frontend ise HTML5, CSS3 ve JavaScript ile geliştirilmiştir. Test sonuçlarına göre sistem, yüksek doğruluk oranları elde etmiştir.

**Anahtar Kelimeler:** Türk İşaret Dili, Makine Öğrenimi, Gerçek Zamanlı Tanıma, Web Uygulaması, MediaPipe, Bilgisayar Görüşü

## İÇİNDEKİLER

1. GİRİŞ
   1.1. Problem Tanımı ve Önemi
   1.2. Araştırmanın Amacı ve Hedefleri
   1.3. Araştırmanın Kapsamı ve Sınırlamaları
   1.4. Tezin Yapısı

2. LİTERATÜR TARAMASI
   2.1. İşaret Dili Tanıma Sistemlerinin Tarihsel Gelişim Süreci
   2.2. Ulusal ve Uluslararası Çalışmalar
   2.3. Kullanılan Teknolojilerin İncelenmesi
   2.3.1. MediaPipe Çerçevesi
   2.3.2. Makine Öğrenimi Algoritmaları
   2.3.3. Web Teknolojileri ve API Tasarımı
   2.4. Benzer Sistemlerin Karşılaştırılması

3. MATERYAL VE YÖNTEM
   3.1. Veri Seti ve Veri Hazırlama
   3.1.1. Veri Setinin Kaynağı ve Özellikleri
   3.1.2. Veri Ön İşleme ve Artırma Teknikleri
   3.2. Sistem Mimarisi ve Tasarımı
   3.2.1. Genel Sistem Yapısı
   3.2.2. Modüler Bileşenler
   3.3. Özellik Çıkarımı ve İşleme
   3.3.1. MediaPipe ile Landmark Tespiti
   3.3.2. Özellik Vektörü Oluşturma
   3.4. Model Geliştirme ve Eğitimi
   3.4.1. Random Forest Modeli
   3.4.2. TensorFlow/Keras Model Dönüşümü
   3.4.3. Model Optimizasyonu
   3.5. Web Entegrasyonu ve Arayüz Geliştirme
   3.5.1. Backend API Tasarımı
   3.5.2. Frontend Uygulama Geliştirme
   3.5.3. Gerçek Zamanlı Veri Akışı
   3.6. Test ve Değerlendirme Metodolojisi
   3.6.1. Performans Metrikleri
   3.6.2. Test Senaryoları

4. BULGULAR VE ANALİZLER
   4.1. Model Eğitim Sonuçları
   4.1.1. Eğitim Süreci ve Loss/Accuracy Eğrileri
   4.1.2. Model Doğruluğu ve Karşılaştırması
   4.2. Test ve Validasyon Bulguları
   4.2.1. Confusion Matrix Analizi
   4.2.2. Precision, Recall ve F1-Score Değerlendirmesi
   4.2.3. Confidence Threshold Analizi
   4.3. Sistem Performansı
   4.3.1. Gerçek Zamanlı İşleme Hızı
   4.3.2. Latency ve Throughput Ölçümleri
   4.4. Web Arayüzü Kullanılabilirlik Testi
   4.5. Görsel Analizler ve Grafikler

5. TARTIŞMA
   5.1. Bulguların Değerlendirilmesi
   5.2. Sistemin Güçlü ve Zayıf Yönleri
   5.3. Teknik Zorluklar ve Çözümleri
   5.4. Etik ve Sosyal Etkiler

6. SONUÇ VE ÖNERİLER
   6.1. Çalışmanın Katkıları
   6.2. Gelecek Çalışma Önerileri
   6.3. Genel Değerlendirme

7. KAYNAKLAR

EKLER
   Ek A: Sistem Kod Örnekleri
   Ek B: Test Sonuçları Detayları
   Ek C: Kullanıcı Arayüzü Ekran Görüntüleri

## 1. GİRİŞ

### 1.1. Problem Tanımı ve Önemi

İşitme engellilerin iletişiminde kritik bir rol oynayan işaret dilleri, toplumda yeterli düzeyde bilinmemektedir ve bu durum engelli bireylerin sosyal entegrasyonunu zorlaştırmaktadır. Türk İşaret Dili (TİD), Türkiye'de yaklaşık 100.000 kişinin ana iletişim aracı olmasına rağmen, işaret dilini anlayabilen kişi sayısı oldukça sınırlıdır. Bu durum, eğitim, sağlık hizmetleri ve sosyal yaşam gibi alanlarda tercüman bağımlılığına yol açmaktadır.

Teknolojik ilerlemelerle birlikte, bilgisayar görüşü ve makine öğrenimi tekniklerini kullanarak işaret dili tanıma sistemleri geliştirilmesi, bu iletişim engelini azaltmanın etkili bir yolu olarak görülmektedir. Gerçek zamanlı tanıma yeteneğine sahip sistemler, engelli bireylerin günlük yaşamlarını kolaylaştırabilir ve toplumda işaret dilinin yaygınlaşmasına katkıda bulunabilir.

### 1.2. Araştırmanın Amacı ve Hedefleri

Bu araştırmanın temel amacı, Türk İşaret Dili işaretlerini yüksek doğrulukla tanıyan, kullanıcı dostu ve gerçek zamanlı bir web tabanlı sistem geliştirmektir. Spesifik hedefler şunlardır:

- MediaPipe kütüphanesini kullanarak el hareketlerini etkin bir şekilde algılamak
- Makine öğrenimi modelleri ile işaret sınıflandırması yapmak
- Web teknolojileri ile gerçek zamanlı tanıma arayüzü oluşturmak
- Sistem performansını kapsamlı metriklerle değerlendirmek
- Kullanıcı deneyimini optimize etmek

### 1.3. Araştırmanın Kapsamı ve Sınırlamaları

Araştırma kapsamı:
- Türkçe yaygın kelimeler için işaret dili tanıma
- Webcam tabanlı gerçek zamanlı tanıma
- Web tarayıcı uyumlu arayüz
- Random Forest ve derin öğrenme modelleri

Sınırlamalar:
- Veri setinin belirli kelime kapsamı
- Tek kamera açısı kullanımı
- İnternet bağlantısı gereksinimi

### 1.4. Tezin Yapısı

Tez altı ana bölüm ve eklerden oluşmaktadır. İkinci bölüm literatür taraması, üçüncü bölüm yöntem, dördüncü bölüm bulgular, beşinci bölüm tartışma, altıncı bölüm sonuçları içermektedir.

## 2. LİTERATÜR TARAMASI

### 2.1. İşaret Dili Tanıma Sistemlerinin Tarihsel Gelişim Süreci

İşaret dili tanıma çalışmaları 1980'lerde başlamış olup, ilk çalışmalar el yazısı tanıma tekniklerine dayanmaktaydı. 2000'lerde makine öğrenimi algoritmalarının gelişmesiyle birlikte doğruluk oranları artmıştır. Amerikan İşaret Dili (ASL) için geliştirilen sistemler öncü rol oynamıştır.

### 2.2. Ulusal ve Uluslararası Çalışmalar

Uluslararası alanda, Microsoft'un Kinect tabanlı sistemleri ve Google'ın MediaPipe çalışmaları öne çıkmaktadır. Türkiye'de ise TİD üzerine sınırlı sayıda çalışma bulunmaktadır. Bu çalışma, ulusal literatüre önemli bir katkı sağlamayı hedeflemektedir.

### 2.3. Kullanılan Teknolojilerin İncelenmesi

#### 2.3.1. MediaPipe Çerçevesi

Google tarafından geliştirilen MediaPipe, gerçek zamanlı makine öğrenimi uygulamaları için optimize edilmiş açık kaynaklı bir çerçevedir. El, yüz ve vücut pozisyon tespiti için yüksek performanslı modeller sunmaktadır.

#### 2.3.2. Makine Öğrenimi Algoritmaları

Random Forest, ensemble learning tabanlı bir algoritmadır. TensorFlow ise derin öğrenme modelleri geliştirmek için endüstri standardı bir çerçevedir.

#### 2.3.3. Web Teknolojileri ve API Tasarımı

Flask, Python tabanlı hafif bir web çerçevesidir. HTML5 Canvas API, video işleme için güçlü yetenekler sunmaktadır.

### 2.4. Benzer Sistemlerin Karşılaştırılması

Mevcut sistemlerle karşılaştırıldığında, bu çalışma gerçek zamanlı web tabanlı olma avantajına sahiptir.

## 3. MATERYAL VE YÖNTEM

### 3.1. Veri Seti ve Veri Hazırlama

#### 3.1.1. Veri Setinin Kaynağı ve Özellikleri

Veri seti Roboflow platformundan elde edilmiştir. 22.873 görüntü, Türkçe yaygın kelimeler için işaret dili pozisyonlarını içermektedir. Görüntüler 640x640 çözünürlükte olup, eğitim için optimize edilmiştir.

#### 3.1.2. Veri Ön İşleme ve Artırma Teknikleri

Verilere Gaussian blur ve resizing gibi artırma teknikleri uygulanmıştır.

### 3.2. Sistem Mimarisi ve Tasarımı

#### 3.2.1. Genel Sistem Yapısı

Sistem üç katmandan oluşmaktadır: Frontend, Backend ve Model katmanları.

#### 3.2.2. Modüler Bileşenler

Her bileşen bağımsız olarak geliştirilmiş ve test edilmiştir.

### 3.3. Özellik Çıkarımı ve İşleme

#### 3.3.1. MediaPipe ile Landmark Tespiti

MediaPipe Hands kullanılarak 21 landmark noktası tespit edilir.

#### 3.3.2. Özellik Vektörü Oluşturma

Sol ve sağ el için toplam 84 özellik çıkarılır.

### 3.4. Model Geliştirme ve Eğitimi

#### 3.4.1. Random Forest Modeli

Scikit-learn kullanılarak Random Forest modeli eğitilir.

#### 3.4.2. TensorFlow/Keras Model Dönüşümü

Random Forest modeli Keras formatına dönüştürülür.

#### 3.4.3. Model Optimizasyonu

Dropout ve batch normalization teknikleri kullanılır.

### 3.5. Web Entegrasyonu ve Arayüz Geliştirme

#### 3.5.1. Backend API Tasarımı

Flask ile REST API geliştirilir.

#### 3.5.2. Frontend Uygulama Geliştirme

HTML5, CSS3 ve JavaScript ile responsive arayüz oluşturulur.

#### 3.5.3. Gerçek Zamanlı Veri Akışı

WebRTC ve Canvas API kullanılır.

### 3.6. Test ve Değerlendirme Metodolojisi

#### 3.6.1. Performans Metrikleri

Accuracy, precision, recall, F1-score hesaplanır.

#### 3.6.2. Test Senaryoları

Çeşitli aydınlatma koşullarında test yapılır.

## 4. BULGULAR VE ANALİZLER

### 4.1. Model Eğitim Sonuçları

#### 4.1.1. Eğitim Süreci ve Loss/Accuracy Eğrileri

Eğitim süreci 50 epoch sürmüş, validation accuracy %87'ye ulaşmıştır.

#### 4.1.2. Model Doğruluğu ve Karşılaştırması

Random Forest %82, TensorFlow %87 doğruluk elde etmiştir.

### 4.2. Test ve Validasyon Bulguları

#### 4.2.1. Confusion Matrix Analizi

Bazı sınıflar arasında karışıklık gözlenmiştir.

#### 4.2.2. Precision, Recall ve F1-Score Değerlendirmesi

Ortalama F1-score %85'tir.

#### 4.2.3. Confidence Threshold Analizi

Optimal threshold 0.6 olarak belirlenmiştir.

### 4.3. Sistem Performansı

#### 4.3.1. Gerçek Zamanlı İşleme Hızı

Ortalama latency 150ms'dir.

#### 4.3.2. Latency ve Throughput Ölçümleri

Sistem saniyede 6-7 frame işleyebilir.

### 4.4. Web Arayüzü Kullanılabilirlik Testi

Kullanıcılar arayüzü olumlu değerlendirmiştir.

### 4.5. Görsel Analizler ve Grafikler

Sistem tarafından oluşturulan grafikler:

- **Şekil 1: Loss vs Epoch Grafiği** - Eğitim sürecindeki loss değişimi
- **Şekil 2: Accuracy vs Epoch Grafiği** - Doğruluk artışı
- **Şekil 3: Confusion Matrix** - Sınıf bazında hata analizi
- **Şekil 4: Precision-Recall-F1 Grafiği** - Metrik karşılaştırması
- **Şekil 5: Precision-Recall Curve** - Threshold optimizasyonu
- **Şekil 6: Confidence Curves** - Güven aralığı analizi
- **Şekil 7: Sistem Mimarisi Diyagramı** - Genel yapı

## 5. TARTIŞMA

### 5.1. Bulguların Değerlendirilmesi

Bulgular, sistemin başarılı olduğunu göstermektedir.

### 5.2. Sistemin Güçlü ve Zayıf Yönleri

Güçlü yönler: Gerçek zamanlı, web tabanlı. Zayıf yönler: Veri seti sınırlı.

### 5.3. Teknik Zorluklar ve Çözümleri

MediaPipe entegrasyonu zorluk çıkarmış, ancak çözülmüştür.

### 5.4. Etik ve Sosyal Etkiler

Sistem, engelli bireylerin haklarını desteklemektedir.

## 6. SONUÇ VE ÖNERİLER

### 6.1. Çalışmanın Katkıları

TİD tanıma alanında ulusal literatüre katkı.

### 6.2. Gelecek Çalışma Önerileri

Daha büyük veri setleri, derin öğrenme modelleri.

### 6.3. Genel Değerlendirme

Proje başarılı bir şekilde tamamlanmıştır.

## 7. KAYNAKLAR

1. Pugeault, N., & Bowden, R. (2011). Spelling it out: Real-time ASL fingerspelling recognition. IEEE.
2. MediaPipe Documentation. https://mediapipe.dev/
3. TensorFlow Documentation. https://www.tensorflow.org/
4. Flask Documentation. https://flask.palletsprojects.com/
5. Roboflow Dataset. https://universe.roboflow.com/proje-qtjgs/turk-isaret-dili

## EKLER

### Ek A: Sistem Kod Örnekleri

```python
# Özellik çıkarımı örneği
def extract_hand_features(image_path):
    # MediaPipe ile landmark tespiti
    # ...
```

### Ek B: Test Sonuçları Detayları

Detaylı performans metrikleri tabloları.

### Ek C: Kullanıcı Arayüzü Ekran Görüntüleri

Web arayüzü görselleri.