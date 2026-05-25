import pickle
import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

def extract_hand_features(image_path):
    """Extract a fixed-length (84) feature vector from both hands (Left + Right) in an image.
    Each hand contributes 42 values (21 landmarks x,y normalized per-hand). Missing hand is zero-padded.
    Order: Left hand features first, then Right hand features.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    # Map handedness to landmarks, keep only best (largest area) per side
    handedness_list = getattr(results, 'multi_handedness', []) or []
    best_by_side = {
        'Left': {'area': -1.0, 'landmarks': None},
        'Right': {'area': -1.0, 'landmarks': None},
    }

    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
        side = None
        if idx < len(handedness_list):
            # Get classification label 'Left' or 'Right'
            side = handedness_list[idx].classification[0].label
        # Fallback if not available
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
    features = left_feats + right_feats  # 84 length
    return features

def load_dataset_from_annotations(data_dir, annotations_file):
    """Load dataset from annotations CSV file"""
    data = []
    labels = []
    
    annotations_path = os.path.join(data_dir, annotations_file)
    
    if not os.path.exists(annotations_path):
        print(f"Annotations file not found: {annotations_path}")
        return data, labels
    
    try:
        # Read annotations CSV
        df = pd.read_csv(annotations_path)
        print(f"Loaded annotations: {len(df)} entries")
        
        # Get unique classes
        unique_classes = df['class'].unique()
        print(f"Found classes: {unique_classes}")
        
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
                    print(f"  Processed {idx + 1}/{len(df)} images")
            else:
                print(f"  Image not found: {filename}")
        
        print(f"  Successfully processed {len(data)} images with hand landmarks")
        
    except Exception as e:
        print(f"Error loading annotations: {e}")
    
    return data, labels

def main():
    print("Loading training data...")
    train_data, train_labels = load_dataset_from_annotations('./TURK_ISARET_DILI/train', '_annotations.csv')
    
    print("Loading validation data...")
    valid_data, valid_labels = load_dataset_from_annotations('./TURK_ISARET_DILI/valid', '_annotations.csv')
    
    # Combine train and valid data
    all_data = train_data + valid_data
    all_labels = train_labels + valid_labels
    
    print(f"\nTotal samples: {len(all_data)}")
    print(f"Total labels: {len(all_labels)}")
    
    if len(all_data) == 0:
        print("No data found! Please check your dataset directories.")
        return
    
    # Convert to numpy arrays with a consistent dtype
    data = np.array(all_data, dtype=np.float32)
    labels = np.array(all_labels)
    
    # Split into train and test sets
    x_train, x_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.2, shuffle=True, stratify=labels, random_state=42
    )
    
    print(f"Training set size: {len(x_train)}")
    print(f"Test set size: {len(x_test)}")
    
    # Train the model
    print("\nTraining RandomForest classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    
    # Make predictions
    y_predict = model.predict(x_test)
    
    # Calculate accuracy
    score = accuracy_score(y_test, y_predict)
    print(f'\n{score * 100:.2f}% of samples were classified correctly!')
    
    # Print detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_predict))
    
    # Save the model
    print("\nSaving model...")
    classes_list = sorted(list(set(all_labels)))
    with open('model.p', 'wb') as f:
        pickle.dump({'model': model, 'classes': classes_list}, f)
    
    print("Model saved as 'model.p'")
    
    # Save the data for later use
    print("Saving processed data...")
    with open('data.pickle', 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)
    
    print("Data saved as 'data.pickle'")

if __name__ == "__main__":
    main()
