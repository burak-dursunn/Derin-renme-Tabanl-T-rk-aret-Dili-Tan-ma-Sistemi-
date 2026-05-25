"""
Basit Flask API - MediaPipe olmadan test için
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import pickle
import json

# Flask uygulaması oluştur
app = Flask(__name__)
CORS(app)

# Global değişkenler
model = None
class_mapping = None
idx_to_class = None

def load_model():
    """Modeli ve class mapping'i yükle"""
    global model, class_mapping, idx_to_class
    
    try:
        # TensorFlow modelini yükle
        model = tf.keras.models.load_model("el_modeli.h5")
        print("✅ TensorFlow model loaded successfully")
        
        # Class mapping'i yükle
        with open("class_mapping.pkl", "rb") as f:
            class_mapping = pickle.load(f)
        
        # Index'ten class'a mapping oluştur
        idx_to_class = {idx: cls for cls, idx in class_mapping.items()}
        
        print(f"✅ Model loaded with {len(class_mapping)} classes")
        print(f"✅ Classes: {list(class_mapping.keys())}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

@app.route('/')
def home():
    """Ana sayfa"""
    return jsonify({
        "message": "Türk İşaret Dili Tanıma API",
        "version": "1.0",
        "status": "active",
        "endpoints": {
            "/predict": "POST - İşaret dili tahmini",
            "/health": "GET - Sistem durumu",
            "/classes": "GET - Desteklenen sınıflar"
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

@app.route('/classes', methods=['GET'])
def get_classes():
    """Desteklenen sınıfları döndür"""
    if class_mapping is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    return jsonify({
        "classes": list(class_mapping.keys()),
        "total_count": len(class_mapping)
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    İşaret dili tahmini endpoint'i
    Test için dummy feature'lar kullanır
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
        
        if not data:
            return jsonify({
                "error": "No data provided",
                "success": False
            }), 400
        
        # Test için dummy feature'lar oluştur (84 uzunluğunda)
        features = np.random.randn(84).astype(np.float32)
        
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
            "message": "Test prediction with dummy data",
            "all_probabilities": {
                idx_to_class[i]: float(prediction_proba[0][i]) 
                for i in range(len(idx_to_class))
            }
        }
        
        print(f"✅ Prediction: {predicted_class} (confidence: {confidence:.3f})")
        
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return jsonify({
            "error": str(e),
            "success": False
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    print("="*60)
    print("GÜN 3-4: BACKEND KURULUMU (Basit Test API)")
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
        print("  POST /predict    - Make prediction (dummy data)")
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

