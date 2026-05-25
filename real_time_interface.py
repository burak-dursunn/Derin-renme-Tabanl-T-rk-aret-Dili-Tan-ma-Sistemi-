"""
Gerçek Zamanlı İşaret Dili Tanıma Arayüzü
MediaPipe olmadan OpenCV ile el tespiti
"""

import cv2
import numpy as np
import pickle
import time
import requests
import json
import base64
from io import BytesIO
from PIL import Image

def load_model():
    """Modeli yükle"""
    try:
        with open('model.p', 'rb') as f:
            model_dict = pickle.load(f)
        model = model_dict['model']
        classes = model_dict['classes']
        print(f"✅ Model yüklendi. Sınıflar: {classes}")
        return model, classes
    except FileNotFoundError:
        print("❌ Model dosyası bulunamadı!")
        return None, None

def detect_hand_region(frame):
    """Basit el tespiti (OpenCV ile)"""
    # Gri tonlamaya çevir
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Gaussian blur uygula
    blurred = cv2.GaussianBlur(gray, (35, 35), 0)
    
    # Threshold uygula
    _, thresh = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Konturları bul
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # En büyük konturu al (el olabilir)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Kontur alanını kontrol et
        area = cv2.contourArea(largest_contour)
        if area > 5000:  # Minimum alan eşiği
            # Bounding box al
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # El bölgesini genişlet
            padding = 20
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(frame.shape[1] - x, w + 2 * padding)
            h = min(frame.shape[0] - y, h + 2 * padding)
            
            return (x, y, w, h), largest_contour
    
    return None, None

def extract_simple_features(frame, hand_bbox):
    """Basit feature extraction (MediaPipe olmadan)"""
    if hand_bbox is None:
        return None
    
    x, y, w, h = hand_bbox
    
    # El bölgesini çıkar
    hand_region = frame[y:y+h, x:x+w]
    
    if hand_region.size == 0:
        return None
    
    # Gri tonlamaya çevir
    gray_hand = cv2.cvtColor(hand_region, cv2.COLOR_BGR2GRAY)
    
    # Boyutu normalize et (28x28)
    resized = cv2.resize(gray_hand, (28, 28))
    
    # Flatten et ve normalize et
    features = resized.flatten().astype(np.float32) / 255.0
    
    # 84 uzunluğuna pad et (MediaPipe formatına uygun)
    if len(features) < 84:
        features = np.pad(features, (0, 84 - len(features)), 'constant')
    elif len(features) > 84:
        features = features[:84]
    
    return features

def predict_with_api(frame):
    """API ile tahmin yap"""
    try:
        # Frame'i base64'e çevir
        _, buffer = cv2.imencode('.jpg', frame)
        img_base64 = base64.b64encode(buffer).decode()
        
        # API'ye gönder
        response = requests.post(
            'http://localhost:5000/predict',
            headers={'Content-Type': 'application/json'},
            data=json.dumps({'image': img_base64}),
            timeout=5
        )
        
        if response.status_code == 200:
            result = response.json()
            if result['success']:
                return result['prediction'], result['confidence']
        
        return None, 0.0
        
    except Exception as e:
        print(f"API hatası: {e}")
        return None, 0.0

def predict_with_model(model, features):
    """Lokal model ile tahmin yap"""
    try:
        if features is None:
            return None, 0.0
        
        # Tahmin yap
        prediction_proba = model.predict_proba([features])
        prediction = model.predict([features])
        
        confidence = np.max(prediction_proba)
        predicted_class = prediction[0]
        
        return predicted_class, confidence
        
    except Exception as e:
        print(f"Model hatası: {e}")
        return None, 0.0

def main():
    print("="*60)
    print("GERÇEK ZAMANLI İŞARET DİLİ TANIMA SİSTEMİ")
    print("="*60)
    
    # Modeli yükle
    model, classes = load_model()
    if model is None:
        print("Model yüklenemedi, sadece API modu kullanılacak")
        use_local_model = False
    else:
        use_local_model = True
    
    # Kamera başlat
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Kamera açılamadı!")
        return
    
    print("✅ Kamera açıldı")
    print("🎯 Kontroller:")
    print("  - 'q': Çıkış")
    print("  - 's': Görüntü kaydet")
    print("  - 'm': Model modu değiştir")
    print("  - 'a': API modu test et")
    
    # Değişkenler
    prediction_history = []
    history_size = 5
    current_prediction = None
    use_api_mode = True  # Varsayılan olarak API modu
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Frame alınamadı")
            break
        
        # Frame'i yatay olarak çevir (ayna efekti)
        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]
        
        # El tespiti yap
        hand_bbox, contour = detect_hand_region(frame)
        
        if hand_bbox is not None:
            x, y, w, h = hand_bbox
            
            # El bölgesini çiz
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Tahmin yap
            if use_api_mode:
                # API modu
                prediction, confidence = predict_with_api(frame)
                mode_text = "API Mode"
            else:
                # Lokal model modu
                features = extract_simple_features(frame, hand_bbox)
                prediction, confidence = predict_with_model(model, features)
                mode_text = "Local Model"
            
            if prediction is not None and confidence > 0.5:
                # Tahmin geçmişine ekle
                prediction_history.append(prediction)
                if len(prediction_history) > history_size:
                    prediction_history.pop(0)
                
                # En sık tahmini al
                from collections import Counter
                if prediction_history:
                    most_common = Counter(prediction_history).most_common(1)[0]
                    current_prediction = most_common[0]
                    
                    # Tahmin bilgisini göster
                    label = f"{current_prediction} ({confidence:.2f})"
                    cv2.putText(frame, label, (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    # Mod bilgisini göster
                    cv2.putText(frame, mode_text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Mevcut tahmini göster
        if current_prediction:
            cv2.putText(frame, f"Current: {current_prediction}", 
                       (10, H-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Kontrol bilgilerini göster
        cv2.putText(frame, "Press 'q' to quit, 'm' to toggle mode, 'a' for API test", 
                   (10, H-60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Frame'i göster
        cv2.imshow('Turkish Sign Language Recognition', frame)
        
        # Klavye girişi kontrol et
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Görüntü kaydet
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"captured_frame_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"✅ Frame kaydedildi: {filename}")
        elif key == ord('m') and use_local_model:
            # Model modu değiştir
            use_api_mode = not use_api_mode
            mode = "API" if use_api_mode else "Local Model"
            print(f"🔄 Mod değiştirildi: {mode}")
        elif key == ord('a'):
            # API test
            print("🔄 API test ediliyor...")
            prediction, confidence = predict_with_api(frame)
            if prediction:
                print(f"✅ API test başarılı: {prediction} ({confidence:.3f})")
            else:
                print("❌ API test başarısız")
    
    # Temizlik
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Uygulama kapatıldı")

if __name__ == "__main__":
    main()

