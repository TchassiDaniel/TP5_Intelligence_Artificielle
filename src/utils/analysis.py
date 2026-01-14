import numpy as np

def calculate_attention_span(attention_weights, threshold=None):
    """
    Calculates metrics related to the attention span from a set of attention weights.

    Args:
        attention_weights (np.ndarray): A numpy array of attention weights,
                                        expected shape (batch_size, output_len, input_len).
        threshold (float, optional): The threshold to consider an attention weight
                                     as significant. If None, it defaults to 1 / input_len.

    Returns:
        A tuple containing:
        - avg_span (float): The average number of input steps that receive significant attention
                            for each output step.
        - avg_position (float): The average position (index) of attention across all steps,
                                weighted by the attention scores.
    """
    if attention_weights is None or attention_weights.size == 0:
        return 0, 0

    batch_size, output_len, input_len = attention_weights.shape

    if threshold is None:
        # Default threshold is uniform attention
        threshold = 1.0 / input_len

    # --- Metric 1: Attention Span (number of significant weights) ---
    significant_weights = attention_weights > threshold
    # Average number of significant weights per output step
    avg_span = significant_weights.sum(axis=-1).mean()

    # --- Metric 2: Average Attention Position ---
    # Create a position vector [0, 1, 2, ..., input_len-1]
    positions = np.arange(input_len)
    
    # Use broadcasting to calculate the weighted sum of positions for each output step
    # weighted_positions shape: (batch_size, output_len)
    weighted_positions = (attention_weights * positions).sum(axis=-1)
    
    # Average position across all batches and output steps
    avg_position = weighted_positions.mean()
    
    return avg_span, avg_position
