import sys
import os
import tensorflow as tf
from tensorflow import keras

# Add src to python path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.layers.attention import SimpleAttention
from src.data.synthetic import generate_synthetic_sequence_data
from src.utils.visualize import visualize_attention_weights
from src.utils.mlflow_utils import MLflowConfig
import numpy as np

def build_gru_attention_model(seq_length, feature_dim, hidden_units=64, num_classes=3):
    """
    Builds a GRU + Attention model for sequence classification.
    """
    inputs = keras.Input(shape=(seq_length, feature_dim))
    
    # GRU Layer (return full sequences for attention)
    gru_output = keras.layers.GRU(
        hidden_units,
        return_sequences=True,
        name='gru_layer'
    )(inputs)
    
    # Apply custom attention
    context_vector, attention_weights = SimpleAttention(name='attention_layer')(gru_output)
    
    # Classification head
    x = keras.layers.Dense(64, activation='relu')(context_vector)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(num_classes, activation='softmax', name='classification_output')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)

    # Separate model to visualize attention
    attention_model = keras.Model(inputs=inputs, outputs=attention_weights)

    return model, attention_model

def run_exercise_1():
    """
    Runs Exercise 1: Implementation and testing of the basic attention layer.
    """
    # --- MLflow Setup ---
    mlflow = MLflowConfig.setup_mlflow()
    mlflow.set_experiment("TP5-Exercise1-BasicAttention")
    
    print("="*60)
    print("Running Exercise 1: Basic Attention Layer")
    print("="*60)

    # --- Parameters ---
    params = {
        "seq_length": 50,
        "feature_dim": 10,
        "hidden_units": 64,
        "num_classes": 3,
        "epochs": 20,
        "batch_size": 32,
        "learning_rate": 1e-3,
    }

    # --- Data Generation ---
    print("\n[1/5] Generating synthetic sequence data...")
    X, y = generate_synthetic_sequence_data(
        seq_length=params["seq_length"], 
        feature_dim=params["feature_dim"], 
        num_classes=params["num_classes"]
    )
    
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    y_train_cat = keras.utils.to_categorical(y_train, num_classes=params["num_classes"])
    y_test_cat = keras.utils.to_categorical(y_test, num_classes=params["num_classes"])
    
    with mlflow.start_run(run_name="Ex1_GRU_Attention") as run:
        mlflow.log_params(params)
        mlflow.log_param("exercise", "1")
        mlflow.log_param("model_type", "gru_attention")
        
        # --- Model Building ---
        print("\n[2/5] Building GRU + Attention model...")
        model, attention_model = build_gru_attention_model(
            seq_length=params["seq_length"],
            feature_dim=params["feature_dim"],
            hidden_units=params["hidden_units"],
            num_classes=params["num_classes"]
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=params["learning_rate"]),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        model.summary()
        
        # --- Model Training ---
        print("\n[3/5] Training model...")
        history = model.fit(
            X_train, y_train_cat,
            batch_size=params["batch_size"],
            epochs=params["epochs"],
            validation_split=0.2,
            verbose=1
        )
        
        # Log metrics per epoch
        for epoch in range(len(history.history['loss'])):
            mlflow.log_metric("train_loss", history.history['loss'][epoch], step=epoch)
            mlflow.log_metric("train_accuracy", history.history['accuracy'][epoch], step=epoch)
            mlflow.log_metric("val_loss", history.history['val_loss'][epoch], step=epoch)
            mlflow.log_metric("val_accuracy", history.history['val_accuracy'][epoch], step=epoch)
        
        # --- Evaluation ---
        print("\n[4/5] Evaluating on test set...")
        predictions = model.predict(X_test)
        attention_weights = attention_model.predict(X_test)
        
        test_loss = keras.losses.categorical_crossentropy(y_test_cat, predictions).numpy().mean()
        test_accuracy = (np.argmax(predictions, axis=1) == y_test).mean()
        
        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("test_accuracy", test_accuracy)
        
        # Visualize and log attention weights
        print("\n[5/5] Visualizing attention and logging artifacts...")
        viz_path = visualize_attention_weights(attention_weights, num_samples=5)
        mlflow.log_artifact(viz_path, "visualizations")
        
        # --- Model Logging ---
        print("\nLogging model to MLflow Registry...")
        mlflow.tensorflow.log_model(
            model=model,
            artifact_path="model",
            registered_model_name=MLflowConfig.MODEL_NAME
        )

        print(f"\n{'='*60}")
        print(f"✓ Exercise 1 Completed!")
        print(f"  Test Accuracy: {test_accuracy:.4f}")
        print(f"  Find results in MLflow Experiment: 'TP5-Exercise1-BasicAttention'")
        print(f"{'='*60}\n")

if __name__ == "__main__":
    run_exercise_1()
