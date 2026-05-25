"""
Gün 3-4: Backend Kurulumu
Flask tabanlı REST API - Türk İşaret Dili Tanıma Sistemi
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import pickle
import cv2
import mediapipe as mp
import base64
from io import BytesIO
from PIL import Image
import logging

# Flask uygulaması oluştur
app = Flask(__name__)
CORS(app)  # Cross-Origin Resource Sharing için

# Logging ayarla
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global değişkenler
model = None
class_mapping = None
idx_to_class = None

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

def load_model():
    """Modeli ve class mapping'i yükle"""
    global model, class_mapping, idx_to_class
    
    try:
        # TensorFlow modelini yükle
        model = tf.keras.models.load_model("el_modeli.h5")
        logger.info("TensorFlow model loaded successfully")
        
        # Class mapping'i yükle
        with open("class_mapping.pkl", "rb") as f:
            class_mapping = pickle.load(f)
        
        # Index'ten class'a mapping oluştur
        idx_to_class = {idx: cls for cls, idx in class_mapping.items()}
        
        logger.info(f"Model loaded with {len(class_mapping)} classes")
        logger.info(f"Classes: {list(class_mapping.keys())}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False

def extract_hand_features_from_image(image):
    """
    Görüntüden el landmark'larını çıkar ve 84 uzunluğunda feature vector döndür
    """
    try:
        # Görüntüyü RGB'ye çevir
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # MediaPipe ile el tespiti
        results = hands.process(image_rgb)
        
        if not results.multi_hand_landmarks:
            logger.warning("No hand landmarks detected")
            return None
        
        # Her el için en iyi landmark'ları seç
        handedness_list = getattr(results, 'multi_handedness', []) or []
        best_by_side = {
            'Left': {'area': -1.0, 'landmarks': None},
            'Right': {'area': -1.0, 'landmarks': None},
        }
        
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            side = None
            if idx < len(handedness_list):
                side = handedness_list[idx].classification[0].label
            
            if side not in ('Left', 'Right'):
                side = 'Left' if best_by_side['Left']['landmarks'] is None else 'Right'
            
            # El alanını hesapla
            xs = [lm.x for lm in hand_landmarks.landmark]
            ys = [lm.y for lm in hand_landmarks.landmark]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            
            if area > best_by_side[side]['area']:
                best_by_side[side]['area'] = area
                best_by_side[side]['landmarks'] = hand_landmarks
        
        def hand_to_features(hand_landmarks):
            """Tek el için feature vector oluştur"""
            if hand_landmarks is None:
                return [0.0] * 42
            
            xs = [lm.x for lm in hand_landmarks.landmark]
            ys = [lm.y for lm in hand_landmarks.landmark]
            min_x, min_y = min(xs), min(ys)
            
            features = []
            for i in range(len(hand_landmarks.landmark)):
                features.append(xs[i] - min_x)  # Normalize x
                features.append(ys[i] - min_y)  # Normalize y
            
            return features if len(features) == 42 else [0.0] * 42
        
        # Sol ve sağ el feature'larını al
        left_features = hand_to_features(best_by_side['Left']['landmarks'])
        right_features = hand_to_features(best_by_side['Right']['landmarks'])
        
        # Toplam 84 feature (sol el 42 + sağ el 42)
        all_features = left_features + right_features
        
        return all_features
        
    except Exception as e:
        logger.error(f"Error extracting features: {e}")
        return None

def base64_to_cv2(base64_string):
    """Base64 string'i OpenCV görüntüsüne çevir"""
    try:
        # data:image/jpeg;base64,... formatını temizle
        if ',' in base64_string:
            base64_string = base64_string.split(',', 1)[1]
        
        # Base64'ü decode et
        image_data = base64.b64decode(base64_string)
        
        # PIL Image'a çevir
        pil_image = Image.open(BytesIO(image_data))
        
        # OpenCV formatına çevir
        cv2_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        return cv2_image
        
    except Exception as e:
        logger.error(f"Error converting base64 to image: {e}")
        return None

@app.route('/')
def home():
    """Ana sayfa - frontend arayüzünü sun"""
    return send_file('index.html')

@app.route('/api')
def api_info():
    """API bilgileri"""
    return jsonify({
        "message": "Türk İşaret Dili Tanıma API",
        "version": "1.0",
        "status": "active",
        "endpoints": {
            "/predict": "POST - İşaret dili tahmini",
            "/health": "GET - Sistem durumu"
        }
    })

@app.route('/health')
def health_check():
    """Sistem durumu kontrolü"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "classes_count": len(class_mapping) if class_mapping else 0
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    İşaret dili tahmini endpoint'i
    Gelen veri: {"image": "base64_encoded_image"}
    """
    try:
        # Model yüklü mü kontrol et
        if model is None:
            return jsonify({
                "error": "Model not loaded",
                "success": False
            }), 500
        
        # JSON verisini al
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                "error": "No image data provided",
                "success": False
            }), 400
        
        # Base64 görüntüyü al
        base64_image = data['image']
        
        # Base64'ü OpenCV görüntüsüne çevir
        cv2_image = base64_to_cv2(base64_image)
        
        if cv2_image is None:
            return jsonify({
                "error": "Invalid image data",
                "success": False
            }), 400
        
        # El feature'larını çıkar
        features = extract_hand_features_from_image(cv2_image)
        
        if features is None:
            return jsonify({
                "error": "No hand detected in image",
                "success": False
            }), 400
        
        # Tahmin yap
        features_array = np.array([features], dtype=np.float32)
        prediction_proba = model.predict(features_array, verbose=0)
        prediction_idx = np.argmax(prediction_proba[0])
        confidence = float(prediction_proba[0][prediction_idx])
        predicted_class = idx_to_class[prediction_idx]
        
        # Sonuçları döndür
        result = {
            "success": True,
            "prediction": predicted_class,
            "confidence": confidence,
            "all_probabilities": {
                idx_to_class[i]: float(prediction_proba[0][i]) 
                for i in range(len(idx_to_class))
            }
        }
        
        logger.info(f"Prediction: {predicted_class} (confidence: {confidence:.3f})")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            "error": str(e),
            "success": False
        }), 500

@app.route('/classes', methods=['GET'])
def get_classes():
    """Desteklenen sınıfları döndür"""
    if class_mapping is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    return jsonify({
        "classes": list(class_mapping.keys()),
        "total_count": len(class_mapping)
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    print("="*60)
    print("GÜN 3-4: BACKEND KURULUMU")
    print("="*60)
    
    # Modeli yükle
    print("Loading model...")
    if load_model():
        print("✅ Model loaded successfully!")
        print(f"✅ {len(class_mapping)} classes available")
        print("✅ API ready to serve requests")
        print("\nStarting Flask server...")
        print("API will be available at: http://localhost:5000")
        print("Endpoints:")
        print("  GET  /           - API info")
        print("  GET  /health     - Health check")
        print("  GET  /classes    - Available classes")
        print("  POST /predict    - Make prediction")
        print("\nPress Ctrl+C to stop the server")
        print("="*60)
        
        # Flask server'ı başlat
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=True,
            threaded=True
        )
    else:
        print("❌ Failed to load model!")
        print("Make sure el_modeli.h5 and class_mapping.pkl files exist.")

