import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def visualize_attention_weights(attention_weights, num_samples=3, save_path="attention_results"):
    """
    Visualizes attention weights from a model and saves the plot to a file.

    Args:
        attention_weights (np.ndarray): The attention weights to visualize, 
                                        expected shape (batch_size, seq_len).
        num_samples (int): The number of samples from the batch to plot.
        save_path (str): The directory where the visualization will be saved.

    Returns:
        str: The path to the saved visualization file.
    """
    os.makedirs(save_path, exist_ok=True)
    
    num_to_plot = min(num_samples, attention_weights.shape[0])
    
    fig, axes = plt.subplots(num_to_plot, 1, figsize=(12, 3 * num_to_plot))
    if num_to_plot == 1:
        axes = [axes]
    
    for i in range(num_to_plot):
        sns.heatmap(
            attention_weights[i:i+1],
            cmap='viridis',
            cbar=True,
            ax=axes[i]
        )
        axes[i].set_title(f'Attention Weights - Sample {i+1}')
        axes[i].set_xlabel('Time Step')
        axes[i].set_ylabel('Sample')
    
    plt.tight_layout()
    save_file = os.path.join(save_path, 'attention_weights.png')
    plt.savefig(save_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_file

def visualize_attention_heatmap(attention_weights, save_path="seq2seq_results"):
    """
    Visualizes Seq2Seq attention weights as a 2D heatmap.

    Args:
        attention_weights (np.ndarray): The attention weights, expected shape
                                        (batch_size, output_len, input_len).
        save_path (str): The directory where the visualization will be saved.

    Returns:
        str: The path to the saved visualization file.
    """
    os.makedirs(save_path, exist_ok=True)
    
    # Take the first sample from the batch to visualize
    sample_idx = 0
    attention_to_plot = attention_weights[sample_idx]  # Shape: (output_len, input_len)
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(attention_to_plot, cmap='viridis', cbar_kws={'label': 'Attention Weight'})
    plt.xlabel('Encoder Time Step (Input)')
    plt.ylabel('Decoder Time Step (Output)')
    plt.title(f'Seq2Seq Attention Heatmap (Sample {sample_idx})')
    plt.tight_layout()
    
    save_file = os.path.join(save_path, 'attention_heatmap.png')
    plt.savefig(save_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_file
