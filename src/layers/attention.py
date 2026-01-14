import tensorflow as tf
from tensorflow.keras import layers

class SimpleAttention(layers.Layer):
    """
    Custom Attention Layer as described in the TP sheet.
    This is a simplified attention mechanism.
    
    e = tanh(W * h + b)
    alpha = softmax(e)
    context = sum(alpha * h)
    """
    
    def __init__(self, **kwargs):
        super(SimpleAttention, self).__init__(**kwargs)
    
    def build(self, input_shape):
        # input_shape: (batch_size, seq_len, hidden_dim)
        self.W = self.add_weight(
            name="att_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True
        )
        super(SimpleAttention, self).build(input_shape)
    
    def call(self, x):
        """
        Args:
            x: Tensor (batch_size, seq_len, hidden_dim)
        
        Returns:
            context_vector: Tensor (batch_size, hidden_dim)
            alignment_weights: Tensor (batch_size, seq_len)
        """
        # Calculate attention scores
        # e_t = tanh(W * h_t + b)
        e = tf.nn.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        e = tf.squeeze(e, axis=-1)
        
        # Apply softmax to get alignment weights
        # alpha_t = softmax(e_t)
        alignment_weights = tf.nn.softmax(e, axis=-1)
        
        # Compute context vector (weighted sum)
        # context = sum(alpha_t * h_t)
        context_vector = tf.reduce_sum(
            x * tf.expand_dims(alignment_weights, -1),
            axis=1
        )
        
        return context_vector, alignment_weights


class ScaledDotProductAttention(layers.Layer):
    """
    Standard Scaled Dot-Product Attention (as in "Attention is All You Need").
    
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    """
    
    def __init__(self, **kwargs):
        super(ScaledDotProductAttention, self).__init__(**kwargs)
    
    def call(self, queries, keys, values, mask=None):
        """
        Args:
            queries: (batch_size, seq_len_q, d_k)
            keys: (batch_size, seq_len_k, d_k)
            values: (batch_size, seq_len_v, d_v)
            mask: Optional mask
        
        Returns:
            output: (batch_size, seq_len_q, d_v)
            attention_weights: (batch_size, seq_len_q, seq_len_k)
        """
        d_k = tf.cast(tf.shape(keys)[-1], tf.float32)
        
        # Calculate scores: QK^T / sqrt(d_k)
        scores = tf.matmul(queries, keys, transpose_b=True)
        scores = scores / tf.math.sqrt(d_k)
        
        # Apply mask if provided
        if mask is not None:
            scores += (mask * -1e9)
        
        # Softmax to get attention weights
        attention_weights = tf.nn.softmax(scores, axis=-1)
        
        # Apply attention weights to values
        output = tf.matmul(attention_weights, values)
        
        return output, attention_weights
