"""
Gün 1-2: Modeli Hazırlama ve Kaydetme
data.pickle'daki gerçek eğitim verileriyle Keras modeli oluşturma

Veri kaynağı: train.py tarafından TURK_ISARET_DILI/train/ ve valid/
klasörlerindeki görüntülerden MediaPipe ile çıkarılmış 84 boyutlu
feature vektörleri (data.pickle dosyası)
"""

import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split


def convert_with_real_data():
    """
    data.pickle'daki gerçek eğitim verileriyle Keras modeli oluştur ve eğit.
    
    data.pickle, train.py tarafından TURK_ISARET_DILI klasöründeki
    görüntülerden MediaPipe ile çıkarılmış feature'ları içerir.
    """
    print("Loading real training data from data.pickle...")

    try:
        # ============================================================
        # 1) GERÇEK EĞİTİM VERİSİNİ YÜKLE
        #    (train.py tarafından TURK_ISARET_DILI görüntülerinden üretilmiş)
        # ============================================================
        with open('data.pickle', 'rb') as f:
            data_dict = pickle.load(f)

        X = np.array(data_dict['data'], dtype=np.float32)
        y_labels = np.array(data_dict['labels'])

        # Sınıf listesini oluştur (sıralı)
        classes = sorted(list(set(y_labels)))
        class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

        # String etiketleri integer'a çevir
        y = np.array([class_to_idx[label] for label in y_labels], dtype=np.int32)

        print(f"Toplam ornek: {len(X)}")
        print(f"Sinif sayisi: {len(classes)}")
        print(f"Siniflar: {classes}")
        print(f"Feature boyutu: {X.shape[1]}")

        # ============================================================
        # 2) TRAIN / VALIDATION AYIRIMI
        # ============================================================
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"\nTrain: {len(X_train)} ornek")
        print(f"Validation: {len(X_val)} ornek")

        # ============================================================
        # 3) KERAS MODELİ OLUŞTUR
        # ============================================================
        input_features = X.shape[1]  # 84

        keras_model = keras.Sequential([
            layers.Dense(256, activation='relu', input_shape=(input_features,)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(len(classes), activation='softmax')
        ])

        keras_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        print("\nModel mimarisi:")
        keras_model.summary()

        # ============================================================
        # 4) EĞİTİM (GERÇEK VERİLERLE)
        # ============================================================
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True
        )

        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )

        print("\nGercek verilerle egitim basliyor...")
        history = keras_model.fit(
            X_train, y_train,
            epochs=100,
            batch_size=64,
            validation_data=(X_val, y_val),
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )

        # Sonuçları göster
        best_val_acc = max(history.history['val_accuracy'])
        best_train_acc = max(history.history['accuracy'])
        print(f"\nEn iyi Train Accuracy: {best_train_acc:.4f}")
        print(f"En iyi Validation Accuracy: {best_val_acc:.4f}")

        # ============================================================
        # 5) MODELİ KAYDET
        # ============================================================
        print("\nModel kaydediliyor...")
        keras_model.save("el_modeli.h5")

        with open("class_mapping.pkl", "wb") as f:
            pickle.dump(class_to_idx, f)

        print("[OK] el_modeli.h5 kaydedildi")
        print("[OK] class_mapping.pkl kaydedildi")

        return keras_model, classes, class_to_idx

    except FileNotFoundError as e:
        print(f"[HATA] Dosya bulunamadi: {e}")
        print("Once train.py calistirarak data.pickle dosyasini olusturun.")
        return None, None, None
    except Exception as e:
        print(f"[HATA] Model olusturma hatasi: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


def test_converted_model():
    """
    Kaydedilen modeli gerçek test verileriyle test et
    """
    print("\n" + "=" * 50)
    print("Model testi basliyor...")

    try:
        # Modeli yükle
        loaded_model = keras.models.load_model("el_modeli.h5")

        # Class mapping'i yükle
        with open("class_mapping.pkl", "rb") as f:
            class_mapping = pickle.load(f)

        idx_to_class = {v: k for k, v in class_mapping.items()}

        # Gerçek test verilerini yükle
        with open('data.pickle', 'rb') as f:
            data_dict = pickle.load(f)

        X = np.array(data_dict['data'], dtype=np.float32)
        y_labels = np.array(data_dict['labels'])

        # Aynı random_state ile aynı split'i elde et
        _, X_test, _, y_test_labels = train_test_split(
            X, y_labels, test_size=0.2, random_state=42, stratify=y_labels
        )

        # Tahminleri al
        predictions = loaded_model.predict(X_test, verbose=0)
        pred_classes = [idx_to_class[np.argmax(p)] for p in predictions]

        # Doğruluk hesapla
        correct = sum(1 for pred, true in zip(pred_classes, y_test_labels) if pred == true)
        accuracy = correct / len(y_test_labels)

        print(f"Test Accuracy: {accuracy:.4f} ({correct}/{len(y_test_labels)})")
        print("[OK] Model testi basarili!")

        return accuracy

    except Exception as e:
        print(f"[HATA] Model testi basarisiz: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    print("=" * 60)
    print("MODEL HAZIRLAMA - Gercek Verilerle Egitim")
    print("=" * 60)

    model, classes, class_mapping = convert_with_real_data()

    if model is not None:
        accuracy = test_converted_model()
        print("\n" + "=" * 60)
        if accuracy and accuracy > 0.90:
            print(f"[OK] Model basariyla egitildi (Test: %{accuracy*100:.1f})")
        else:
            print(f"[UYARI] Model dogrulugu dusuk: %{accuracy*100:.1f}" if accuracy else "[HATA]")
        print("[OK] el_modeli.h5 olusturuldu")
        print("[OK] class_mapping.pkl olusturuldu")
        print("=" * 60)
    else:
        print("\n[HATA] Model olusturma basarisiz!")
