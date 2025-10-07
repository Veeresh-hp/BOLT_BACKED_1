import cv2
import numpy as np
import tensorflow as tf
import dlib
import os
import h5py
import json

# Load model
MODEL_PATH = "model/lip_reader_cnn_lstm.h5"
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file {MODEL_PATH} not found.")
    exit()
def load_model_robust(path):
    """Attempt to load a Keras HDF5 model robustly.

    Steps:
    - Try normal tf.keras.models.load_model
    - If it fails due to legacy 'batch_shape' entries, attempt to repair the
      JSON model_config by removing 'batch_shape'/'batch_input_shape' recursively
      and retry model_from_config (retrying with a DTypePolicy mapping if needed).
    - On other failures, re-raise the exception so caller can fallback to
      rebuilding the architecture and loading weights.
    """
    try:
        return tf.keras.models.load_model(path)
    except Exception as e:
        msg = str(e)
        # Only attempt repair for the known batch_shape deserialization issue
        if "batch_shape" in msg or "Unrecognized keyword arguments: ['batch_shape']" in msg:
            print("Detected batch_shape deserialization error. Attempting to repair HDF5 model config...")
            try:
                with h5py.File(path, 'r') as f:
                    if 'model_config' not in f.attrs:
                        raise RuntimeError('No model_config in HDF5 attributes')
                    model_config = f.attrs['model_config']
                    if isinstance(model_config, bytes):
                        model_config = model_config.decode('utf-8')
                    config = json.loads(model_config)

                    # Normalize top-level config into {'class_name','config'} form
                    if isinstance(config, dict) and 'class_name' in config and 'config' in config:
                        top_cfg = config
                    elif isinstance(config, dict) and 'config' in config and isinstance(config['config'], dict):
                        top_cfg = config
                    else:
                        top_cfg = {'class_name': 'Sequential', 'config': config}

                    # Recursively strip deprecated/unsupported keys
                    def sanitize(obj):
                        if isinstance(obj, dict):
                            for bad in ('batch_shape', 'batch_input_shape'):
                                if bad in obj:
                                    obj.pop(bad, None)
                            # recurse
                            for k, v in list(obj.items()):
                                sanitize(v)
                        elif isinstance(obj, list):
                            for item in obj:
                                sanitize(item)

                    sanitize(top_cfg)

                    # Try to rebuild model from sanitized config
                    try:
                        model = tf.keras.models.model_from_config(top_cfg)
                    except ValueError as ve:
                        # Handle legacy dtype policy name saved as 'DTypePolicy'
                        if 'DTypePolicy' in str(ve) or 'Unknown dtype policy' in str(ve):
                            from tensorflow.keras.mixed_precision import Policy as KerasPolicy
                            custom = {'DTypePolicy': KerasPolicy}
                            model = tf.keras.models.model_from_config(top_cfg, custom_objects=custom)
                        else:
                            raise

                    # Load weights from HDF5
                    model.load_weights(path)
                    print("✅ Successfully repaired and loaded model (weights restored).")
                    return model
            except Exception as e2:
                print("Failed to repair model file:", e2)
                raise
        # If not the batch_shape issue, re-raise for higher-level fallback
        raise


# Load word list early (needed if we must rebuild architecture)
PROCESSED_DATA_DIR = "processed_data/"
if not os.path.exists(PROCESSED_DATA_DIR):
    print(f"Error: Processed data directory {PROCESSED_DATA_DIR} not found.")
    exit()
words = sorted([d for d in os.listdir(PROCESSED_DATA_DIR) if os.path.isdir(os.path.join(PROCESSED_DATA_DIR, d)) and d != 'metadata'])
if not words:
    print("Error: No words found in processed_data/.")
    exit()
word_to_index = {word: i for i, word in enumerate(words)}
index_to_word = {i: word for word, i in word_to_index.items()}
print(f"Loaded words: {words}")

# Try robust load, otherwise rebuild architecture and load weights
try:
    model = load_model_robust(MODEL_PATH)
    print(f"\n✅ Loaded model from {MODEL_PATH}")
except Exception as e:
    print("Couldn't deserialize model config; attempting to rebuild architecture and load weights...")
    try:
        import train_model
        num_classes = len(words)
        model = train_model.build_cnn_lstm_model(num_classes)
        try:
            model.load_weights(MODEL_PATH)
            print("✅ Successfully rebuilt model and loaded weights.")
        except Exception:
            print("Full weight load failed — attempting name-based load and skipping mismatched layers...")
            model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
            print("✅ Weights loaded by name with mismatched layers skipped.")

        # If output size differs, adjust mapping (warn user)
        try:
            n_outputs = int(model.output_shape[-1])
            if n_outputs != len(words):
                print(f"Warning: model outputs ({n_outputs}) != processed_data words ({len(words)}).")
                if n_outputs < len(words):
                    trimmed = words[:n_outputs]
                    index_to_word = {i: w for i, w in enumerate(trimmed)}
                    word_to_index = {w: i for i, w in index_to_word.items()}
                    print(f"Using first {n_outputs} words for prediction: {trimmed}")
                else:
                    padded = words + [f"unknown_{i}" for i in range(n_outputs - len(words))]
                    index_to_word = {i: w for i, w in enumerate(padded)}
                    word_to_index = {w: i for i, w in index_to_word.items()}
                    print(f"Model expects {n_outputs} outputs; added placeholder labels.")
        except Exception:
            pass
    except Exception as e2:
        print("Failed to rebuild model and load weights:", e2)
        raise

# Setup Dlib
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("model/shape_predictor_68_face_landmarks.dat")

# Load OpenCV face cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Constants
FRAME_COUNT = 22
MOVEMENT_THRESHOLD = 1500  # For lip movement detection

# Webcam capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()
print("\nPress 'L' to start prediction, 'Q' to exit...")

frames = []
recording = False
predicted_word = ""
prev_lip_region = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 1)

    # Fallback to OpenCV
    if len(faces) == 0:
        faces_opencv = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3)
        if len(faces_opencv) > 0:
            (x, y, w, h) = faces_opencv[0]
            x_min, x_max = x, x + w
            y_min, y_max = y + int(h * 0.6), y + h
            faces = [dlib.rectangle(x_min, y_min, x_max, y_max)]
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

    if len(faces) > 0:
        face = faces[0]
        landmarks = predictor(gray, face)

        x_min = min([landmarks.part(i).x for i in range(48, 68)])
        x_max = max([landmarks.part(i).x for i in range(48, 68)])
        y_min = min([landmarks.part(i).y for i in range(48, 68)])
        y_max = max([landmarks.part(i).y for i in range(48, 68)])

        x_min = max(0, x_min - 10)
        x_max = min(frame.shape[1], x_max + 10)
        y_min = max(0, y_min - 10)
        y_max = min(frame.shape[0], y_max + 10)

        box_width = x_max - x_min
        box_height = y_max - y_min
        if box_width > box_height:
            center_y = (y_min + y_max) // 2
            y_min = max(0, center_y - box_width // 2)
            y_max = min(frame.shape[0], center_y + box_width // 2)
        else:
            center_x = (x_min + x_max) // 2
            x_min = max(0, center_x - box_height // 2)
            x_max = min(frame.shape[1], center_x + box_height // 2)

        lip_region = frame[y_min:y_max, x_min:x_max]
        lip_region = cv2.resize(lip_region, (112, 80))
        gray_lip = cv2.cvtColor(lip_region, cv2.COLOR_BGR2GRAY)

        # Check for lip movement
        lip_moving = False
        if prev_lip_region is not None:
            diff = np.sum(np.abs(gray_lip - prev_lip_region))
            if diff > MOVEMENT_THRESHOLD:
                lip_moving = True
        prev_lip_region = gray_lip.copy()

        # Preprocess frame
        blurred = cv2.GaussianBlur(gray_lip, (5, 5), 0)
        min_pixel = np.min(blurred)
        max_pixel = np.max(blurred)
        contrast_stretched = (blurred - min_pixel) / (max_pixel - min_pixel + 1e-5) * 255
        contrast_stretched = contrast_stretched.astype(np.uint8)
        bilateral_filtered = cv2.bilateralFilter(contrast_stretched, 5, 75, 75)
        sharpen_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(bilateral_filtered, -1, sharpen_kernel)
        final_processed = cv2.GaussianBlur(sharpened, (3, 3), 0)
        normalized = final_processed / 255.0

        # Only append frames if lips are moving
        if recording and lip_moving:
            frames.append(normalized)

        # Predict when enough frames are collected
        if recording and len(frames) == FRAME_COUNT:
            input_sequence = np.array(frames, dtype=np.float32)
            input_sequence = np.expand_dims(input_sequence, axis=0)
            input_sequence = np.expand_dims(input_sequence, axis=-1)
            prediction = model.predict(input_sequence)
            predicted_index = np.argmax(prediction)
            predicted_word = index_to_word[predicted_index]
            print(f"\nPredicted Word: {predicted_word}")
            frames = []
            recording = False
    else:
        print("No face detected, skipping frame.")
        prev_lip_region = None

    if predicted_word:
        cv2.putText(frame, f"Predicted: {predicted_word}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Lip Reader - Press 'L' to start", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('l') and not recording:
        print("\nRecording started")
        recording = True
        frames = []

cap.release()
cv2.destroyAllWindows()
print("\nLive Lip Reading Stopped.")
