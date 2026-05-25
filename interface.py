import pickle
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import Counter

# ==========================================
# UI Configuration & Colors (BGR format)
# ==========================================
COLOR_TEXT_MAIN = (255, 255, 255)
COLOR_TEXT_DIM = (180, 180, 180)
COLOR_PANEL_BG = (20, 20, 20)
COLOR_BBOX = (0, 200, 100)      # Greenish
COLOR_WARN = (0, 100, 255)      # Orange

CONFIDENCE_THRESHOLD = 0.6
HISTORY_SIZE = 5


def load_model():
    """Load the trained model from disk."""
    try:
        with open('model.p', 'rb') as f:
            model_dict = pickle.load(f)
        model = model_dict['model']
        classes = model_dict['classes']
        print(f"Model loaded successfully. Classes: {classes}")
        return model, classes
    except FileNotFoundError:
        print("Model file 'model.p' not found! Please run train.py first.")
        return None, None


def extract_hand_features(frame, hands):
    """
    Extract a fixed-length (84) feature vector from both hands in a frame.
    Order: Left hand (42) + Right hand (42). Missing hand is zero-padded.
    Returns features, landmarks_to_draw, and bbox coords per hand.
    """
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if not results.multi_hand_landmarks:
        return None, None, (None, None)

    handedness_list = getattr(results, 'multi_handedness', []) or []
    best_by_side = {
        'Left': {'area': -1.0, 'landmarks': None, 'xs': None, 'ys': None},
        'Right': {'area': -1.0, 'landmarks': None, 'xs': None, 'ys': None},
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
            best_by_side[side] = {
                'area': area,
                'landmarks': hand_landmarks,
                'xs': xs,
                'ys': ys
            }

    def hand_to_features(xs, ys, hand_landmarks):
        if hand_landmarks is None or xs is None or ys is None:
            return [0.0] * 42
        min_x, min_y = min(xs), min(ys)
        feats = []
        for i in range(len(hand_landmarks.landmark)):
            feats.append(xs[i] - min_x)
            feats.append(ys[i] - min_y)
        return feats if len(feats) == 42 else [0.0] * 42

    left_feats = hand_to_features(
        best_by_side['Left']['xs'],
        best_by_side['Left']['ys'],
        best_by_side['Left']['landmarks']
    )
    right_feats = hand_to_features(
        best_by_side['Right']['xs'],
        best_by_side['Right']['ys'],
        best_by_side['Right']['landmarks']
    )
    features = left_feats + right_feats

    to_draw = []
    if best_by_side['Left']['landmarks'] is not None:
        to_draw.append(best_by_side['Left']['landmarks'])
    if best_by_side['Right']['landmarks'] is not None:
        to_draw.append(best_by_side['Right']['landmarks'])

    all_xs, all_ys = [], []
    for side in ('Left', 'Right'):
        if best_by_side[side]['xs'] is not None:
            all_xs += best_by_side[side]['xs']
        if best_by_side[side]['ys'] is not None:
            all_ys += best_by_side[side]['ys']

    if not all_xs or not all_ys:
        return None, None, (None, None)

    return features, to_draw, (all_xs, all_ys)


def draw_overlay_panel(frame, h, w, prediction, confidence):
    """Draw a modern, semi-transparent status panel at the bottom."""
    panel_height = 80
    y_start = h - panel_height
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_start), (w, h), COLOR_PANEL_BG, -1)
    # Add thin border line at the top of the panel
    cv2.line(overlay, (0, y_start), (w, y_start), (60, 60, 60), 1)
    
    # Blend overlay with original frame
    alpha = 0.85
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    if prediction:
        # Prediction Text
        pred_text = f"{prediction.upper()}"
        cv2.putText(frame, pred_text, (30, y_start + 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, COLOR_TEXT_MAIN, 2, cv2.LINE_AA)
        
        # Confidence Bar Background
        bar_x = 250
        bar_y = y_start + 35
        bar_w = w - bar_x - 40
        bar_h = 10
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (50, 50, 50), -1)
        
        # Confidence Bar Fill
        fill_w = int(bar_w * confidence)
        fill_color = COLOR_BBOX if confidence >= 0.7 else COLOR_WARN
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                          fill_color, -1)
            
        # Confidence Text
        conf_text = f"Güven: %{int(confidence * 100)}"
        cv2.putText(frame, conf_text, (bar_x, bar_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT_DIM, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "İşaret Bekleniyor...", (30, y_start + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_TEXT_DIM, 1, cv2.LINE_AA)


def draw_bounding_box(frame, x1, y1, x2, y2, prediction, confidence):
    """Draw a clean bounding box around the detected hand(s)."""
    # Main bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BBOX, 2)
    
    if prediction:
        # Label background
        label = f"{prediction} %{int(confidence*100)}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        
        # Draw filled rectangle for text background
        cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1),
                      COLOR_BBOX, -1)
        
        # Draw text
        cv2.putText(frame, label, (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)


def main():
    model, classes = load_model()
    if model is None:
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("No camera found!")
            return

    prediction_history = []
    current_prediction = None
    current_confidence = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror image for natural interaction
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        features, hand_landmarks, (x_coords, y_coords) = extract_hand_features(frame, hands)
        hand_detected = False

        if features is not None and hand_landmarks is not None:
            hand_detected = True

            for landmark in hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    landmark,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

            try:
                features_arr = np.asarray(features, dtype=np.float32).reshape(1, -1)
                prediction_proba = model.predict_proba(features_arr)
                prediction = model.predict(features_arr)
                confidence = np.max(prediction_proba)

                if confidence > CONFIDENCE_THRESHOLD:
                    predicted_class = prediction[0]
                    prediction_history.append(predicted_class)
                    
                    if len(prediction_history) > HISTORY_SIZE:
                        prediction_history.pop(0)

                    most_common = Counter(prediction_history).most_common(1)[0]
                    current_prediction = most_common[0]
                    current_confidence = float(confidence)

                    if x_coords and y_coords:
                        x1 = max(0, int(min(x_coords) * w) - 20)
                        y1 = max(0, int(min(y_coords) * h) - 20)
                        x2 = min(w, int(max(x_coords) * w) + 20)
                        y2 = min(h, int(max(y_coords) * h) + 20)
                        draw_bounding_box(frame, x1, y1, x2, y2, current_prediction, current_confidence)

            except Exception as e:
                print(f"Prediction error: {e}")

        # Top-left info text
        cv2.putText(frame, "[Q] Cikis  [S] Kaydet", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

        # Draw UI
        draw_overlay_panel(frame, h, w,
                           current_prediction if hand_detected else None,
                           current_confidence if hand_detected else 0.0)

        cv2.imshow('Turk Isaret Dili Tanima Sistemi', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' or ESC
            break
        elif key == ord('s'):
            filename = f"captured_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Frame saved as {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
