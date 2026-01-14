import sys
import os
import numpy as np

# Add src to python path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.synthetic import generate_time_series_data
from src.models.seq2seq import Seq2Seq
from src.utils.mlflow_utils import MLflowConfig
from src.utils.analysis import calculate_attention_span
from src.utils.visualize import visualize_attention_heatmap
from tensorflow import keras

def run_exercise_2():
    """
    Runs Exercise 2: Training a Seq2Seq model with attention for time series forecasting.
    """
    # --- MLflow Setup ---
    mlflow = MLflowConfig.setup_mlflow()
    mlflow.set_experiment("TP5-Exercise2-LSTM-Attention-Seq2Seq")
    
    print("="*60)
    print("Running Exercise 2: Seq2Seq with Cross-Attention")
    print("="*60)

    # --- Parameters ---
    params = {
        "input_len": 50,
        "output_len": 10,
        "lstm_units": 64,
        "attention_units": 32,
        "epochs": 30,
        "batch_size": 32,
        "learning_rate": 1e-3,
    }

    # --- Data Generation ---
    print("\n[1/6] Generating synthetic time series data...")
    X, y = generate_time_series_data(
        num_samples=1000,
        input_len=params["input_len"],
        output_len=params["output_len"]
    )
    
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    with mlflow.start_run(run_name="Ex2_BiLSTM_CrossAttention") as run:
        mlflow.log_params(params)
        mlflow.log_param("exercise", "2")
        mlflow.log_param("model_type", "seq2seq_attention")
        
        # --- Model Building ---
        print("\n[2/6] Building Seq2Seq model...")
        model = Seq2Seq(
            lstm_units=params["lstm_units"],
            attention_units=params["attention_units"],
            output_len=params["output_len"],
            output_dim=1
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=params["learning_rate"]),
            loss='mse',
            metrics=['mae']
        )
        # Build the model by calling it on a sample batch
        model([X_train[:1], y_train[:1]])
        model.summary()

        # --- Model Training ---
        print("\n[3/6] Training model with teacher forcing...")
        # The decoder input is the target sequence (y_train) for teacher forcing
        history = model.fit(
            [X_train, y_train], y_train,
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
        
        # --- Evaluation ---
        print("\n[4/6] Evaluating on test set...")
        test_loss, test_mae = model.evaluate([X_test, y_test], y_test, verbose=0)
        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("test_mae", test_mae)

        # --- Attention Analysis ---
        print("\n[5/6] Analyzing attention patterns...")
        # To get attention weights, we need to do a manual prediction loop
        encoder_output, state_h, _ = model.encoder(X_test)
        
        attention_weights_list = []
        hidden_state = state_h
        decoder_input = y_test # Using teacher forcing for this analysis too
        
        for t in range(params["output_len"]):
            _, hidden_state, attention_weights = model.decoder(
                decoder_input[:, t:t+1, :], hidden_state, encoder_output
            )
            attention_weights_list.append(attention_weights.numpy())
            
        # Reshape attention weights to (batch, output_len, input_len)
        attention_array = np.transpose(np.array(attention_weights_list), (1, 0, 2))
        
        attention_span, avg_position = calculate_attention_span(attention_array)
        mlflow.log_metric("attention_span", attention_span)
        mlflow.log_metric("avg_attention_position", avg_position)
        
        # --- Logging Artifacts ---
        print("\n[6/6] Visualizing attention and logging artifacts...")
        viz_path = visualize_attention_heatmap(attention_array, save_path="seq2seq_artifacts")
        mlflow.log_artifact(viz_path, "visualizations")
        
        mlflow.tensorflow.log_model(
            model=model,
            artifact_path="model-seq2seq",
            registered_model_name=f"{MLflowConfig.MODEL_NAME}-seq2seq"
        )
        
        print(f"\n{'='*60}")
        print(f"✓ Exercise 2 Completed!")
        print(f"  Test Loss (MSE): {test_loss:.6f}")
        print(f"  Test MAE: {test_mae:.6f}")
        print(f"  Attention Span: {attention_span:.2f} steps")
        print(f"  Find results in MLflow Experiment: 'TP5-Exercise2-LSTM-Attention-Seq2Seq'")
        print(f"{'='*60}\n")

if __name__ == "__main__":
    run_exercise_2()
