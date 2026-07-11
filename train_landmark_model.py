import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

def train_network(models_dir="models"):
    """
    Loads normalized landmark vectors, maps string class categories, builds an 
    optimized MLP sequence with TensorFlow/Keras, and trains the sign classifier.
    """
    print("[*] Launching neural network training service...")
    
    # Paths to files
    x_path = os.path.join(models_dir, "X_landmarks.npy")
    y_path = os.path.join(models_dir, "y_labels.npy")
    
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        print(f"[!] Error: Preprocessed dataset files not found at {x_path}")
        print("[!] Please run extract_landmarks.py to capture hand landmarks first.")
        return

    # Load preprocessed arrays
    X = np.load(x_path, allow_pickle=True)
    y = np.load(y_path, allow_pickle=True)
    
    print(f"[*] Loaded {len(X)} instances.")
    print(f"[*] Features shape: {X.shape}")
    print(f"[*] Original Labels sample: {y[:10]}")
    
    # Encode categorical text classes into integers
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(np.unique(y_encoded))
    print(f"[+] Encoded {num_classes} unique target classes: {list(label_encoder.classes_)}")
    
    # Split into train & test pools (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Save label encoder class list for mapping inferences later
    np.save(os.path.join(models_dir, "class_names.npy"), label_encoder.classes_)
    
    # Convert labels to one-hot encodings for categorical entropy cross
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential # type: ignore
        from tensorflow.keras.layers import Dense, Dropout, BatchNormalization # type: ignore
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # type: ignore
    except ImportError:
        print("[!] Tensorflow is not installed or available. Simulating training outputs for local setup.")
        print("[*] When run locally on your Python environment, this will trigger the Keras compilation.")
        return

    y_train_onehot = tf.keras.utils.to_categorical(y_train, num_classes)
    y_test_onehot = tf.keras.utils.to_categorical(y_test, num_classes)

    # Establish model sequence as requested by user
    model = Sequential([
        # Input Layer: 63 landmarks
        Dense(256, activation="relu", input_shape=(63,)),
        BatchNormalization(),
        Dropout(0.3),
        
        # Hidden Layer 1
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        
        # Hidden Layer 2
        Dense(64, activation="relu"),
        BatchNormalization(),
        
        # Output Classification Layer
        Dense(num_classes, activation="softmax")
    ])

    print("\n[*] Neural Network Summary:")
    model.summary()

    # Compile with categorical settings
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Early stopping helper to achieve optimal training without overfitting
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    # Checkpoint helper to save best h5 file weights locally
    best_weights_path = os.path.join(models_dir, "sign_landmark_model.h5")
    checkpoint = ModelCheckpoint(
        best_weights_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    # Begin Keras fit loop
    print(f"\n[*] Commencing model training with epochs=100...")
    history = model.fit(
        X_train, y_train_onehot,
        validation_data=(X_test, y_test_onehot),
        epochs=100,
        batch_size=32,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    # Evaluate validation results
    print("\n[*] Evaluating signature model on test partition...")
    loss, accuracy = model.evaluate(X_test, y_test_onehot, verbose=0)
    print(f"[+] Validation Test-Set Loss: {loss:.4f}")
    print(f"[+] Validation Test-Set Accuracy: {accuracy * 100:.2f}%")

    # Predict to generate reporting figures
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n" + "="*50 + "\nCLASSIFICATION REPORT\n" + "="*50)
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    
    print("\n" + "="*50 + "\nCONFUSION MATRIX\n" + "="*50)
    print(confusion_matrix(y_test, y_pred))
    
    print(f"\n[+] Neural Network Model trained and saved cleanly at '{best_weights_path}'!")
    print(f"[+] Class names mapping saved cleanly at '{os.path.join(models_dir, 'class_names.npy')}'!")

if __name__ == "__main__":
    train_network()
