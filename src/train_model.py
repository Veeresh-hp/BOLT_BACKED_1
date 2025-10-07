import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from tensorflow.keras.utils import Sequence, to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv3D, MaxPooling3D, TimeDistributed, Flatten, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
# --- Configuration ---
PROCESSED_DATA_DIR = "processed_data/"
OUTPUT_DIR = "model/"
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "lip_reader_cnn_lstm.h5")
BATCH_SIZE = 8 # Reduced for stability with smaller datasets
EPOCHS = 50
LEARNING_RATE = 0.0001
INPUT_SHAPE = (22, 80, 112, 1) # Frames, Height, Width, Channels

# --- DataGenerator Class (Unchanged) ---
class DataGenerator(Sequence):
    def __init__(self, file_paths, labels, batch_size, num_classes, shuffle=True):
        self.file_paths = file_paths
        self.labels = labels
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.file_paths))
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.file_paths) / self.batch_size))

    def __getitem__(self, index):
        batch_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_paths = [self.file_paths[i] for i in batch_indexes]
        batch_labels = [self.labels[i] for i in batch_indexes]
        
        X = np.array([np.load(file_path) for file_path in batch_paths])
        X = np.expand_dims(X, axis=-1)
        y = to_categorical(batch_labels, num_classes=self.num_classes)
        
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

# --- Model Architecture (Unchanged) ---
def build_cnn_lstm_model(num_classes):
    model = Sequential([
        Conv3D(16, (3, 5, 5), activation='relu', input_shape=INPUT_SHAPE, padding='same'),
        MaxPooling3D((1, 2, 2)),
        BatchNormalization(),
        
        Conv3D(32, (3, 3, 3), activation='relu', padding='same'),
        MaxPooling3D((1, 2, 2)),
        BatchNormalization(),
        
        Conv3D(64, (3, 3, 3), activation='relu', padding='same'),
        MaxPooling3D((1, 2, 2)),
        BatchNormalization(),

        TimeDistributed(Flatten()),
        
        LSTM(128, return_sequences=False),
        Dropout(0.5),
        
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return model

# --- NEW FUNCTION: Plot Training History ---
def plot_training_history(history, output_dir):
    """Plots and saves the training and validation accuracy and loss."""
    # Plot accuracy
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'))
    plt.show()
    print(f"✅ Training history plots saved to {output_dir}")

# --- UPDATED FUNCTION: Plot Confusion Matrix ---
def plot_confusion_matrix(model, generator, class_names, output_dir):
    """Calculates, plots, and saves the confusion matrix."""
    # Predict probabilities for the entire validation set
    y_pred_probs = model.predict(generator)
    # Get the class with the highest probability for each prediction
    y_pred = np.argmax(y_pred_probs, axis=1)
    # Get the true labels from the generator
    y_true = generator.labels
    
    # Ensure y_true has the same length as y_pred
    # This handles cases where the last batch is not full
    if len(y_true) != len(y_pred):
        num_batches = len(generator)
        y_true = y_true[:num_batches * generator.batch_size]
        y_true = y_true[:len(y_pred)]

    # ✨ FIX: Get the unique labels that are ACTUALLY in the validation set
    unique_labels = np.unique(np.concatenate((y_true, y_pred)))
    
    # ✨ FIX: Filter the class names to only include those present in the validation set
    actual_class_names = [class_names[i] for i in unique_labels]

    # Calculate the confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
    
    # Plot the confusion matrix using the corrected labels
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=actual_class_names)
    
    fig, ax = plt.subplots(figsize=(10, 10))
    disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.show()
    print(f"✅ Confusion matrix saved to {output_dir}")

# --- Main Training Script ---
if __name__ == "__main__":
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load file paths and labels
    words = sorted([
        d for d in os.listdir(PROCESSED_DATA_DIR) 
        if os.path.isdir(os.path.join(PROCESSED_DATA_DIR, d)) and d != 'metadata'
    ])
    if not words:
        print(f"Error: No processed data found in '{PROCESSED_DATA_DIR}'.")
        exit()

    word_to_index = {word: i for i, word in enumerate(words)}
    NUM_CLASSES = len(words)
    print(f"Training on {NUM_CLASSES} words: {words}")

    X_paths, y_labels = [], []
    for word, index in word_to_index.items():
        word_dir = os.path.join(PROCESSED_DATA_DIR, word)
        for take_file in os.listdir(word_dir):
            if take_file.endswith(".npy"):
                X_paths.append(os.path.join(word_dir, take_file))
                y_labels.append(index)
    
    if not X_paths:
        print("Error: No .npy files found.")
        exit()

    # Split strategy:
    # - For classes with >=2 samples, perform a stratified split so train/val keep proportions
    # - For rare classes (<2 samples), assign all their samples to the training set only
    from collections import Counter
    label_counts = Counter(y_labels)
    rare_labels = [label for label, cnt in label_counts.items() if cnt < 2]
    stratify_labels = [label for label, cnt in label_counts.items() if cnt >= 2]

    if rare_labels:
        problematic_words = [words[label] for label in rare_labels]
        print("Warning: The following classes have fewer than 2 samples and will be placed entirely into the training set:", problematic_words)

    # Build index lists per label
    indices_by_label = {label: [i for i, y in enumerate(y_labels) if y == label] for label in label_counts}

    # Prepare lists for stratified splitting (only labels with enough samples)
    X_for_stratify = []
    y_for_stratify = []
    for label in stratify_labels:
        for idx in indices_by_label[label]:
            X_for_stratify.append(X_paths[idx])
            y_for_stratify.append(label)

    # If there are no classes with >=2 samples, fall back to a simple random split
    if len(X_for_stratify) == 0:
        print("No classes have >=2 samples — performing a random split without stratification.")
        X_train_paths, X_val_paths, y_train, y_val = train_test_split(
            X_paths, y_labels, test_size=0.2, random_state=42
        )
    else:
        # Stratified split on the subset
        X_train_strat, X_val_paths, y_train_strat, y_val = train_test_split(
            X_for_stratify, y_for_stratify, test_size=0.2, random_state=42, stratify=y_for_stratify
        )

        # Collect rare-class samples entirely into training
        X_train_rare = []
        y_train_rare = []
        for label in rare_labels:
            for idx in indices_by_label[label]:
                X_train_rare.append(X_paths[idx])
                y_train_rare.append(label)

        # Final training lists = stratified-train + rare-class samples
        X_train_paths = X_train_strat + X_train_rare
        y_train = y_train_strat + y_train_rare

    classes_present = np.unique(y_train)
    class_weights = class_weight.compute_class_weight(
        'balanced', classes=classes_present, y=y_train
    )
    # Map actual class labels to their weights
    weights_map = {int(cl): float(w) for cl, w in zip(classes_present, class_weights)}
    # Keras expects class_weight keys to be 0..(num_classes-1). Fill missing labels with 0.0
    class_weights_dict = {i: weights_map.get(i, 0.0) for i in range(NUM_CLASSES)}
    print("Classes present in y_train:", classes_present)
    print("Class weights calculated (filled to NUM_CLASSES):", class_weights_dict)

    # Create data generators
    train_generator = DataGenerator(X_train_paths, y_train, BATCH_SIZE, NUM_CLASSES)
    val_generator = DataGenerator(X_val_paths, y_val, BATCH_SIZE, NUM_CLASSES, shuffle=False)
    
    # Build and compile the model
    model = build_cnn_lstm_model(NUM_CLASSES)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        # ✨ NEW: Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001, verbose=1)
    ]

    # Train the model
    print("\nTraining model...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights_dict
    )

    print(f"\n✅ Training complete. Best model saved to {MODEL_SAVE_PATH}")
    
    # Evaluate and visualize results
    print("\n--- Final Evaluation ---")
    loss, accuracy = model.evaluate(val_generator)
    print(f"Final Validation Accuracy: {accuracy:.4f}")
    
    # ✨ NEW: Call the new plotting functions
    plot_training_history(history, OUTPUT_DIR)
    plot_confusion_matrix(model, val_generator, class_names=words, output_dir=OUTPUT_DIR)