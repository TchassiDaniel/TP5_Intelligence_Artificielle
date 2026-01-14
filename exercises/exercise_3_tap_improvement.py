import sys
import os
import numpy as np

# Add src to python path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.synthetic import generate_moving_mnist_data
from src.models.tap_architectures import ImprovedTAPModel
from src.utils.mlflow_utils import MLflowConfig
from tensorflow import keras

def run_exercise_3():
    """
    Runs Exercise 3: Training and evaluating the Improved TAP model
    for long-term sequence reconstruction.
    """
    # --- MLflow Setup ---
    mlflow = MLflowConfig.setup_mlflow()
    mlflow.set_experiment("TP5-Exercise3-ImprovedTAP")

    print("="*60)
    print("Running Exercise 3: Improved TAP Architecture")
    print("="*60)

    # --- Parameters ---
    params = {
        "seq_len": 16,
        "img_size": 32,
        "latent_dim": 128,
        "memory_size": 32,
        "transformer_heads": 4,
        "hierarchical_levels": 3,
        "epochs": 50, # As in the original script
        "batch_size": 16,
        "learning_rate": 1e-3
    }
    output_dim = params["img_size"] * params["img_size"]

    # --- Data Generation ---
    print(f"\n[1/4] Generating Moving MNIST-like data ({params['seq_len']} frames of {params['img_size']}x{params['img_size']})...")
    # Using a smaller dataset for faster demonstration
    X = generate_moving_mnist_data(
        num_samples=200, 
        seq_len=params["seq_len"], 
        img_size=params["img_size"]
    )
    
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    
    with mlflow.start_run(run_name="Ex3_ImprovedTAP_LongTerm") as run:
        mlflow.log_params(params)
        mlflow.log_param("exercise", "3")
        mlflow.log_param("model_type", "improved_tap")
        
        # --- Model Building ---
        print("\n[2/4] Building Improved TAP Model...")
        model = ImprovedTAPModel(
            latent_dim=params["latent_dim"],
            seq_len=params["seq_len"],
            memory_size=params["memory_size"],
            transformer_heads=params["transformer_heads"],
            output_dim=output_dim
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=params["learning_rate"]),
            loss='mse',
            metrics=['mae']
        )
        # Build the model by calling it on a sample batch
        model(X_train[:1])
        model.summary()
        
        trainable_params = sum([w.shape.num_elements() for w in model.trainable_weights])
        mlflow.log_param("trainable_parameters", trainable_params)
        
        # --- Model Training ---
        print("\n[3/4] Training model for reconstruction task...")
        # The task is to reconstruct the input sequence
        history = model.fit(
            X_train, X_train,
            batch_size=params["batch_size"],
            epochs=params["epochs"],
            validation_split=0.2,
            verbose=1
        )
        
        # Log metrics per epoch
        for epoch in range(len(history.history['loss'])):
            mlflow.log_metric("train_loss", history.history['loss'][epoch], step=epoch)
            mlflow.log_metric("train_mae", history.history['mae'][epoch], step=epoch)
            mlflow.log_metric("val_loss", history.history['val_loss'][epoch], step=epoch)
            mlflow.log_metric("val_mae", history.history['val_mae'][epoch], step=epoch)
        
        # --- Evaluation & Logging ---
        print("\n[4/4] Evaluating on test set and logging artifacts...")
        test_loss, test_mae = model.evaluate(X_test, X_test, verbose=0)
        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("test_mae", test_mae)
        
        mlflow.tensorflow.log_model(
            model=model,
            artifact_path="model-tap-improved",
            registered_model_name=f"{MLflowConfig.MODEL_NAME}-tap-improved"
        )
        
        print_research_insights()
        
        print(f"\n{'='*60}")
        print(f"✓ Exercise 3 Completed!")
        print(f"  Test Reconstruction Loss (MSE): {test_loss:.6f}")
        print(f"  Find results in MLflow Experiment: 'TP5-Exercise3-ImprovedTAP'")
        print(f"{'='*60}\n")

def print_research_insights():
    """Prints a summary of the architectural improvements."""
    insights = """
    ================================================================
    RESEARCH INSIGHTS & ARCHITECTURAL SUMMARY
    ================================================================
    This model proposes a novel architecture for long-term video
    sequence modeling, inspired by the TAP paper, with three key
    enhancements:

    1. Hierarchical Temporal Encoder:
       - Processes the input sequence at multiple time scales using
         parallel LSTMs with different pooling sizes.
       - This allows the model to capture both fine-grained (frame-
         to-frame) and coarse-grained (segment-level) dynamics.

    2. Temporal Transformer Block:
       - Applied to the hierarchically encoded features.
       - Uses self-attention to explicitly model relationships
         between all points in the sequence, overcoming the
         limitations of RNNs for very long-range dependencies.

    3. Memory-Augmented Module:
       - A small, learned external memory (like a key-value store).
       - The model learns to write important "keyframes" or states
         into memory and read from it using an attention mechanism.
       - This provides a stable, global context to prevent drift
         and maintain consistency over long sequences.

    Expected Benefits:
    - Superior performance on tasks requiring long-term consistency.
    - More robust handling of periodic or recurring patterns.
    - Reduced error accumulation in generative video tasks.
    ================================================================
    """
    print(insights)

if __name__ == "__main__":
    run_exercise_3()
