import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input


def load_data(filepath: str) -> pd.DataFrame:
    """Load the credit card dataset and print basic summary statistics."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. "
            "Please download 'creditcard.csv' from Kaggle and place it in the 'dataset/' folder."
        )

    df = pd.read_csv(filepath)

    print("=== Step 1: Data Loading ===")
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

    print("First 5 rows:")
    print(df.head(), "\n")

    print("Dataset info:")
    df.info()
    print()

    missing_count = df.isnull().sum().sum()
    duplicate_count = df.duplicated().sum()
    print(f"Missing values: {missing_count}")
    print(f"Duplicate rows: {duplicate_count}\n")

    class_counts = df["Class"].value_counts()
    class_percent = df["Class"].value_counts(normalize=True) * 100
    print("Class distribution:")
    print(f"  Normal (0): {class_counts.get(0, 0)} ({class_percent.get(0, 0):.4f}%)")
    print(f"  Fraud  (1): {class_counts.get(1, 0)} ({class_percent.get(1, 0):.4f}%)\n")

    return df


def preprocess_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Drop duplicate rows, separate features and labels, split into train/test sets,
    keep only normal transactions for training, and scale features without data leakage.
    """
    df = df.drop_duplicates()
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Split before scaling so test data never influences the scaler
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Autoencoder trains ONLY on normal transactions (Class == 0)
    X_train_normal = X_train_full[y_train_full == 0]

    # Fit scaler only on normal training data, then transform train and test
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_normal)
    X_test_scaled = scaler.transform(X_test)

    print("=== Step 2: Data Preprocessing ===")
    print(f"Training set (normal only): {X_train_scaled.shape[0]} rows, {X_train_scaled.shape[1]} features")
    print(f"Test set (normal + fraud):  {X_test_scaled.shape[0]} rows")
    print(f"  Test Normal (0): {(y_test == 0).sum()}")
    print(f"  Test Fraud  (1): {(y_test == 1).sum()}\n")

    return X_train_scaled, X_test_scaled, y_test.values, scaler


def build_autoencoder(input_dim: int) -> Sequential:
    """Build a simple Keras Sequential Autoencoder."""
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(16, activation="relu"),   # Encoder
        Dense(8, activation="relu"),    # Latent representation (bottleneck)
        Dense(16, activation="relu"),   # Decoder
        Dense(input_dim, activation="linear"),  # Reconstruct original features
    ])
    model.compile(optimizer="adam", loss="mse")

    print("=== Step 3: Autoencoder Architecture ===")
    model.summary()
    print()
    return model


def train_autoencoder(model: Sequential, X_train: np.ndarray, epochs: int = 20, batch_size: int = 256):
    """Train the autoencoder only on normal transactions and plot the loss."""
    print("=== Step 4: Training Autoencoder ===")
    history = model.fit(
        X_train,
        X_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,  # 10% of normal training data used for validation
        shuffle=True,
        verbose=1,
    )

    os.makedirs("model", exist_ok=True)
    model_path = os.path.join("model", "autoencoder.keras")
    model.save(model_path)
    print(f"\nSaved trained model to '{model_path}'.")

    # Plot training vs validation loss
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Autoencoder Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.legend()
    plt.tight_layout()
    loss_plot_path = os.path.join("model", "loss_plot.png")
    plt.savefig(loss_plot_path)
    plt.close()
    print(f"Saved loss plot to '{loss_plot_path}'.\n")

    return history


def detect_anomalies(model: Sequential, X_train: np.ndarray, X_test: np.ndarray):
    """
    Calculate reconstruction errors (MSE) and flag anomalies using a threshold
    derived solely from normal training transactions (mean + 3 * std).
    """
    # Reconstruction error on normal training data
    train_reconstructions = model.predict(X_train, verbose=0)
    train_mse = np.mean(np.square(X_train - train_reconstructions), axis=1)

    # Threshold: mean + 3 standard deviations of normal training errors
    threshold = float(np.mean(train_mse) + 3 * np.std(train_mse))

    # Reconstruction error on test data
    test_reconstructions = model.predict(X_test, verbose=0)
    test_mse = np.mean(np.square(X_test - test_reconstructions), axis=1)

    # Flag transactions whose reconstruction error exceeds the threshold
    y_pred = (test_mse > threshold).astype(int)

    print("=== Step 5: Anomaly Detection ===")
    print(f"Selected threshold (mean + 3*std of normal train MSE): {threshold:.6f}")
    print(f"Total test transactions: {len(X_test)}")
    print(f"Flagged as anomalies:    {int(y_pred.sum())}\n")

    return test_mse, y_pred, threshold


def evaluate_model(y_test: np.ndarray, y_pred: np.ndarray, test_mse: np.ndarray, threshold: float):
    """Evaluate anomaly predictions against actual fraud labels."""
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred)

    detected_fraud = int(((y_pred == 1) & (y_test == 1)).sum())
    actual_fraud = int((y_test == 1).sum())

    print("=== Step 6: Model Evaluation ===")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Detected fraud transactions: {detected_fraud} / {actual_fraud}")
    print("Confusion Matrix (rows=Actual [0,1], cols=Predicted [0,1]):")
    print(cm, "\n")

    # Save metrics and test results for the Streamlit dashboard
    metrics = {
        "total_transactions": int(len(y_test)),
        "flagged_transactions": int(y_pred.sum()),
        "detected_fraud": detected_fraud,
        "actual_fraud": actual_fraud,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "threshold": threshold,
    }
    with open(os.path.join("model", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    results_df = pd.DataFrame({
        "reconstruction_error": test_mse,
        "predicted_anomaly": y_pred,
        "actual_class": y_test,
    })
    results_df.to_csv(os.path.join("model", "test_results.csv"), index=False)


if __name__ == "__main__":
    tf.random.set_seed(42)
    np.random.seed(42)

    DATA_PATH = os.path.join("dataset", "creditcard.csv")
    df = load_data(DATA_PATH)
    X_train, X_test, y_test, scaler = preprocess_data(df)
    model = build_autoencoder(X_train.shape[1])
    train_autoencoder(model, X_train, epochs=20, batch_size=256)
    test_mse, y_pred, threshold = detect_anomalies(model, X_train, X_test)
    evaluate_model(y_test, y_pred, test_mse, threshold)
