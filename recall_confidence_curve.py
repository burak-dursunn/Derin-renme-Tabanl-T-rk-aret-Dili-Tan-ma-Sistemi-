"""
Recall-Confidence Eğrisi Oluşturma Scripti
Sadece Recall vs Confidence Threshold grafiği oluşturur
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score, recall_score, f1_score

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 100
sns.set_style("whitegrid")

def load_test_results():
    """Test sonuçlarını yükle ve olasılıkları hesapla"""
    try:
        with open('test_results.pickle', 'rb') as f:
            results = pickle.load(f)
        
        # Modeli yükle
        with open('model.p', 'rb') as f:
            model_dict = pickle.load(f)
        model = model_dict['model']
        classes = model_dict['classes']
        
        # Test verilerini al
        test_data = results['test_data']
        test_labels = results['test_labels']
        
        # Olasılıkları hesapla (RandomForest için predict_proba)
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(test_data)
        else:
            # Eğer predict_proba yoksa, sadece tahminler
            predictions = results['predictions']
            y_pred_proba = np.zeros((len(predictions), len(classes)))
            for i, pred in enumerate(predictions):
                y_pred_proba[i, pred] = 1.0  # Basit yaklaşım
        
        return {
            'y_true': test_labels,
            'y_pred_proba': y_pred_proba,
            'classes': classes
        }
        
    except FileNotFoundError:
        print("❌ test_results.pickle veya model.p bulunamadı.")
        return None

def plot_recall_confidence_curve():
    """Recall vs Confidence Threshold eğrisi oluştur"""
    print("📊 Recall-Confidence Eğrisi Oluşturuluyor...")

    # Test sonuçlarını yükle
    results = load_test_results()
    if results is None:
        return

    y_true = results['y_true']
    y_pred_proba = results['y_pred_proba']
    classes = results['classes']

    # Confidence threshold'ları (0.1'den 0.9'a)
    thresholds = np.arange(0.1, 1.0, 0.05)

    # Her threshold için recall hesapla
    recall_scores = []

    for threshold in thresholds:
        # Threshold uygulayarak tahminler
        y_pred_threshold = (y_pred_proba.max(axis=1) >= threshold).astype(int)

        # Sadece doğru tahmin edilenler için recall hesapla
        # (Bu basit bir yaklaşım, multiclass için macro average kullan)
        try:
            recall = recall_score(y_true, y_pred_threshold, average='macro', zero_division=0)
            recall_scores.append(recall)
        except:
            recall_scores.append(0)

    # Grafik oluştur
    plt.figure(figsize=(10, 6))

    plt.plot(thresholds, recall_scores, 'b-', linewidth=3, marker='o', markersize=6,
             label='Recall (Macro Average)', color='#2E86AB')

    # Optimal threshold işaretle (en yüksek recall)
    best_idx = np.argmax(recall_scores)
    best_threshold = thresholds[best_idx]
    best_recall = recall_scores[best_idx]

    plt.scatter(best_threshold, best_recall, s=100, c='red', marker='*',
                label=f'Optimal Threshold: {best_threshold:.2f}\nRecall: {best_recall:.3f}')

    # Grafik özellikleri
    plt.xlabel('Confidence Threshold', fontsize=14, fontweight='bold')
    plt.ylabel('Recall Score', fontsize=14, fontweight='bold')
    plt.title('Recall vs Confidence Threshold\nTürk İşaret Dili Tanıma Sistemi',
              fontsize=16, fontweight='bold', pad=20)
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)
    plt.xlim(0.05, 0.95)

    # Eksen değerlerini göster
    plt.xticks(np.arange(0.1, 1.0, 0.1))
    plt.yticks(np.arange(0, 1.1, 0.1))

    # Metin ekleme
    plt.text(0.02, 0.98, f'En Yüksek Recall: {best_recall:.3f}\nThreshold: {best_threshold:.2f}',
             transform=plt.gca().transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()

    # Kaydet
    plt.savefig('plots/recall_confidence_curve.png', dpi=300, bbox_inches='tight')
    print("✅ Grafik kaydedildi: plots/recall_confidence_curve.png")

    # Göster
    plt.show()

if __name__ == "__main__":
    plot_recall_confidence_curve()