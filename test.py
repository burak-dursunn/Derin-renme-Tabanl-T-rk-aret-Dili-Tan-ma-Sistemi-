import pickle
import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

def extract_hand_features(image_path):
    """Extract a fixed-length (84) feature vector from both hands (Left + Right) in an image.
    Each hand contributes 42 values; missing hand is zero-padded. Order: Left then Right.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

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

        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_by_side[side]['area']:
            best_by_side[side]['area'] = area
            best_by_side[side]['landmarks'] = hand_landmarks

    def hand_to_features(hand_landmarks):
        if hand_landmarks is None:
            return [0.0] * 42
        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]
        min_x, min_y = min(xs), min(ys)
        feats = []
        for i in range(len(hand_landmarks.landmark)):
            feats.append(xs[i] - min_x)
            feats.append(ys[i] - min_y)
        if len(feats) != 42:
            return [0.0] * 42
        return feats

    left_feats = hand_to_features(best_by_side['Left']['landmarks'])
    right_feats = hand_to_features(best_by_side['Right']['landmarks'])
    features = left_feats + right_feats
    return features

def load_test_dataset_from_annotations(data_dir, annotations_file):
    """Load test dataset from annotations CSV file"""
    data = []
    labels = []
    
    annotations_path = os.path.join(data_dir, annotations_file)
    
    if not os.path.exists(annotations_path):
        print(f"Annotations file not found: {annotations_path}")
        return data, labels
    
    try:
        # Read annotations CSV
        df = pd.read_csv(annotations_path)
        print(f"Loaded test annotations: {len(df)} entries")
        
        # Get unique classes
        unique_classes = df['class'].unique()
        print(f"Found test classes: {unique_classes}")
        
        # Process each image
        for idx, row in df.iterrows():
            filename = row['filename']
            class_name = row['class']
            
            # Construct full image path
            img_path = os.path.join(data_dir, filename)
            
            if os.path.exists(img_path):
                features = extract_hand_features(img_path)
                
                if features is not None and len(features) == 84:
                    data.append(features)
                    labels.append(class_name)
                
                # Progress indicator
                if (idx + 1) % 100 == 0:
                    print(f"  Processed {idx + 1}/{len(df)} test images")
            else:
                print(f"  Test image not found: {filename}")
        
        print(f"  Successfully processed {len(data)} test images with hand landmarks")
        
    except Exception as e:
        print(f"Error loading test annotations: {e}")
    
    return data, labels

def plot_confusion_matrix(y_true, y_pred, classes):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Turkish Sign Language Recognition')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    # Load the trained model
    print("Loading trained model...")
    try:
        with open('model.p', 'rb') as f:
            model_dict = pickle.load(f)
        model = model_dict['model']
        classes = model_dict['classes']
        print(f"Model loaded successfully. Classes: {classes}")
    except FileNotFoundError:
        print("Model file 'model.p' not found! Please run train.py first.")
        return
    
    # Load test data
    print("\nLoading test data...")
    test_data, test_labels = load_test_dataset_from_annotations('./TURK_ISARET_DILI/test', '_annotations.csv')
    
    if len(test_data) == 0:
        print("No test data found! Please check your test directory.")
        return
    
    print(f"\nTest samples: {len(test_data)}")
    
    # Convert to numpy arrays
    X_test = np.array(test_data, dtype=np.float32)
    y_test = np.asarray(test_labels)
    
    # Make predictions
    print("\nMaking predictions on test data...")
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f'\nTest Accuracy: {accuracy * 100:.2f}%')
    
    # Print detailed classification report
    print("\nClassification Report:")
    # Some classes might be missing in predictions; align target names
    try:
        print(classification_report(y_test, y_pred, target_names=classes))
    except Exception:
        print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    print("\nGenerating confusion matrix...")
    plot_confusion_matrix(y_test, y_pred, classes)
    
    # Save test results
    print("\nSaving test results...")
    results = {
        'test_data': X_test,
        'test_labels': y_test,
        'predictions': y_pred,
        'accuracy': accuracy
    }
    
    with open('test_results.pickle', 'wb') as f:
        pickle.dump(results, f)
    
    print("Test results saved as 'test_results.pickle'")
    
    # Print some example predictions
    print("\nExample predictions:")
    for i in range(min(10, len(y_test))):
        print(f"True: {y_test[i]}, Predicted: {y_pred[i]}")

if __name__ == "__main__":
    main()
