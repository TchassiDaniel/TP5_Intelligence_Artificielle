import numpy as np

def generate_synthetic_sequence_data(num_samples=1000, seq_length=50, feature_dim=10, num_classes=3):
    """
    Generates synthetic sequences to test attention mechanisms.
    Each class has a specific pattern at a different time in the sequence.

    Args:
        num_samples (int): Total number of sequences to generate.
        seq_length (int): Length of each sequence.
        feature_dim (int): Dimensionality of features at each time step.
        num_classes (int): Number of distinct classes.

    Returns:
        tuple: A tuple containing:
            - X (np.ndarray): The generated sequences, shape (num_samples, seq_length, feature_dim).
            - y (np.ndarray): The class labels, shape (num_samples,).
    """
    np.random.seed(42)
    
    X = np.zeros((num_samples, seq_length, feature_dim))
    y = np.zeros(num_samples, dtype=np.int32)
    
    for i in range(num_samples):
        class_label = np.random.randint(0, num_classes)
        y[i] = class_label
        
        # Create a sequence with a specific pattern based on the class label
        signal_region = (0, 0)
        if class_label == 0:
            # Class 0: signal in the first half
            signal_region = (0, seq_length // 2)
        elif class_label == 1:
            # Class 1: signal in the second half
            signal_region = (seq_length // 2, seq_length)
        else:
            # Class 2: signal in the middle
            signal_region = (seq_length // 3, 2 * seq_length // 3)

        for t in range(seq_length):
            if signal_region[0] <= t < signal_region[1]:
                # Inside the signal region
                X[i, t, :] = np.random.normal(1.0, 0.2, feature_dim)
            else:
                # Outside the signal region (noise)
                X[i, t, :] = np.random.normal(0.0, 0.1, feature_dim)
    
    return X, y

def generate_time_series_data(num_samples=1000, input_len=50, output_len=10):
    """
    Generates complex synthetic time series data for Seq2Seq models.
    The series is a combination of sine waves with varying frequencies and a long-term trend.

    Args:
        num_samples (int): Total number of time series to generate.
        input_len (int): Length of the input sequence for the encoder.
        output_len (int): Length of the output sequence for the decoder to predict.

    Returns:
        tuple: A tuple containing:
            - X (np.ndarray): The input sequences, shape (num_samples, input_len, 1).
            - y (np.ndarray): The target sequences, shape (num_samples, output_len, 1).
    """
    np.random.seed(42)
    
    X = np.zeros((num_samples, input_len, 1))
    y = np.zeros((num_samples, output_len, 1))
    
    for i in range(num_samples):
        # Generate random parameters for each series to ensure variety
        freq1 = np.random.uniform(0.05, 0.2)
        freq2 = np.random.uniform(0.1, 0.3)
        phase1 = np.random.uniform(0, 2 * np.pi)
        phase2 = np.random.uniform(0, 2 * np.pi)
        trend = np.random.uniform(-0.01, 0.01)
        
        # Generate the full sequence
        total_length = input_len + output_len
        t = np.arange(total_length)
        
        series = (np.sin(2 * np.pi * freq1 * t + phase1) + 
                  0.5 * np.sin(2 * np.pi * freq2 * t + phase2) +
                  trend * t +
                  np.random.normal(0, 0.1, total_length)) # Add some noise
        
        # Split into input (X) and output (y)
        X[i, :, 0] = series[:input_len]
        y[i, :, 0] = series[input_len:]
    
    return X, y

def generate_moving_mnist_data(num_samples=100, seq_len=16, img_size=32):
    """
    Generates a simplified version of Moving MNIST data.
    A square moves across a canvas, bouncing off the edges. This is used
    to test a model's ability to learn long-term temporal dependencies.

    Args:
        num_samples (int): The number of video sequences to generate.
        seq_len (int): The number of frames in each sequence.
        img_size (int): The height and width of each frame.

    Returns:
        np.ndarray: The generated data, shape (num_samples, seq_len, img_size * img_size).
    """
    np.random.seed(42)
    
    # The data is returned as flattened images
    X = np.zeros((num_samples, seq_len, img_size * img_size))
    
    for i in range(num_samples):
        # Initial random position and velocity for the square
        x_pos = np.random.randint(5, img_size - 10)
        y_pos = np.random.randint(5, img_size - 10)
        vx = np.random.uniform(-2, 2)
        vy = np.random.uniform(-2, 2)
        
        for t in range(seq_len):
            frame = np.zeros((img_size, img_size))
            
            # Draw a 5x5 square at the current position
            x = int(x_pos)
            y = int(y_pos)
            size = 5
            
            frame[max(0, y):min(img_size, y + size), 
                  max(0, x):min(img_size, x + size)] = 1.0
            
            X[i, t] = frame.flatten()
            
            # Update position
            x_pos += vx
            y_pos += vy
            
            # Bounce off the edges
            if x_pos < 0 or x_pos > img_size - size:
                vx = -vx
            if y_pos < 0 or y_pos > img_size - size:
                vy = -vy
    
    return X
