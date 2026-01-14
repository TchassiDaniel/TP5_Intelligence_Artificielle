import numpy as np
import os
import sys

# Add src to python path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.mlflow_utils import MLflowConfig

def analyze_scaled_attention():
    """
    Performs and logs a theoretical analysis of Scaled Dot-Product Attention.
    Demonstrates the necessity of the scaling factor.
    """
    mlflow = MLflowConfig.setup_mlflow()
    mlflow.set_experiment("TP5-Theory-Analysis")
    
    with mlflow.start_run(run_name="Scaled_Attention_Analysis"):
        mlflow.log_param("analysis_type", "theoretical")
        
        print("\n" + "="*70)
        print("THEORETICAL ANALYSIS: Scaled Dot-Product Attention")
        print("="*70)
        
        # --- Part 1: Why the scaling factor is necessary ---
        d_k_values = [16, 64, 256, 512]
        
        print("\nDemonstration of the scaling factor's effect on variance:")
        print("-" * 70)
        
        theoretical_explanation = (
            "The dot product of two vectors with variance 1 and mean 0 results in a new vector "
            "with variance d_k (the dimension of the vectors). If d_k is large, the variance of the "
            "attention scores becomes very large. This pushes the softmax function into regions where "
            "its gradient is close to zero, causing vanishing gradients during backpropagation. "
            "Scaling by 1/sqrt(d_k) normalizes the variance back to 1, stabilizing the training."
        )
        mlflow.log_text(theoretical_explanation, "explanation/scaling_factor.md")

        for d_k in d_k_values:
            # Simulate Q and K with standard normal distribution (mean=0, variance=1)
            q = np.random.randn(1, 10, d_k)
            k = np.random.randn(1, 10, d_k)
            
            # Attention scores without scaling
            scores_no_scale = np.matmul(q, k.transpose(0, 2, 1))
            
            # Attention scores with scaling
            scores_scaled = scores_no_scale / np.sqrt(d_k)
            
            var_no_scale = np.var(scores_no_scale)
            var_scaled = np.var(scores_scaled)
            
            print(f"d_k = {d_k:4d} | Var(unscaled): {var_no_scale:8.2f} | Var(scaled): {var_scaled:6.2f}")
            
            mlflow.log_metric(f"variance_unscaled_dk_{d_k}", var_no_scale)
            mlflow.log_metric(f"variance_scaled_dk_{d_k}", var_scaled)
        
        print("\nConclusion: Scaling by 1/sqrt(d_k) keeps the variance of the scores close to 1, preventing softmax saturation.\n")
        
        # --- Part 2: Self-Attention vs. Cross-Attention ---
        print("Self-Attention vs Cross-Attention:")
        print("-" * 70)
        
        self_attention_explanation = (
            "**Source**: Q, K, and V are all derived from the *same* input sequence.\n"
            "**Purpose**: To model internal relationships within a single sequence. It allows each element to 'look' at all other elements in the sequence to compute its representation.\n"
            "**Example**: Transformer Encoders (e.g., in BERT) use self-attention to build context-aware word embeddings."
        )
        cross_attention_explanation = (
            "**Source**: Q is derived from one sequence (e.g., the decoder's state), while K and V are derived from *another* sequence (e.g., the encoder's output).\n"
            "**Purpose**: To align two different sequences. It allows a model to focus on relevant parts of a source sequence while generating a target sequence.\n"
            "**Example**: Encoder-decoder architectures for machine translation or image captioning."
        )

        print("Self-Attention:")
        print("  - Q, K, V come from the SAME sequence.")
        print("  - Goal: To learn the internal structure of a sequence.")
        print("\nCross-Attention:")
        print("  - Q comes from a target sequence, K and V come from a source sequence.")
        print("  - Goal: To align two different sequences.")
        
        mlflow.log_text(self_attention_explanation, "explanation/self_attention.md")
        mlflow.log_text(cross_attention_explanation, "explanation/cross_attention.md")
        
        print("="*70)
        print("✓ Analysis complete. Check MLflow for logged explanations and metrics.")
        print("="*70 + "\n")

if __name__ == "__main__":
    analyze_scaled_attention()
