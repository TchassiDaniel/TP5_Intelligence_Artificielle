import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class TemporalTransformerBlock(layers.Layer):
    """
    A Temporal Transformer Block to capture long-range dependencies in sequences.
    This implementation uses standard Multi-Head Attention.
    """
    
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1, **kwargs):
        super(TemporalTransformerBlock, self).__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.dropout_rate = dropout_rate

        self.mha = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate
        )
        self.ffn = keras.Sequential([
            layers.Dense(dff, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(d_model)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
    
    def call(self, x, training=False):
        # Self-attention sub-layer
        attn_output = self.mha(query=x, value=x, key=x, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        
        # Feed-forward sub-layer
        ffn_output = self.ffn(out1, training=training)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2


class MemoryAugmentedModule(layers.Layer):
    """
    An external memory module inspired by Memory Networks.
    It learns a set of memory slots (keys and values) and retrieves information
    based on a query, allowing it to store "keyframes" or important states.
    """
    
    def __init__(self, memory_size, key_dim, value_dim, **kwargs):
        super(MemoryAugmentedModule, self).__init__(**kwargs)
        self.memory_size = memory_size
        self.key_dim = key_dim
        self.value_dim = value_dim
        
        self.query_proj = layers.Dense(key_dim)
        
    def build(self, input_shape):
        self.memory_keys = self.add_weight(
            name="memory_keys",
            shape=(self.memory_size, self.key_dim),
            initializer="glorot_uniform",
            trainable=True
        )
        self.memory_values = self.add_weight(
            name="memory_values",
            shape=(self.memory_size, self.value_dim),
            initializer="glorot_uniform",
            trainable=True
        )
    
    def call(self, query):
        """
        Reads from memory using the query.
        
        Args:
            query (tf.Tensor): A tensor of shape (batch_size, query_dim).
        
        Returns:
            A tuple containing:
            - retrieved_memory (tf.Tensor): The memory content retrieved, shape (batch_size, value_dim).
            - attention_weights (tf.Tensor): The weights of the memory slots, shape (batch_size, memory_size).
        """
        query_transformed = self.query_proj(query)  # Shape: (batch_size, key_dim)
        
        # Compute attention scores between the query and memory keys
        scores = tf.matmul(query_transformed, self.memory_keys, transpose_b=True)  # Shape: (batch_size, memory_size)
        attention_weights = tf.nn.softmax(scores, axis=-1)
        
        # Retrieve weighted values from memory
        retrieved_memory = tf.matmul(attention_weights, self.memory_values)  # Shape: (batch_size, value_dim)
        
        return retrieved_memory, attention_weights


class HierarchicalTemporalEncoder(layers.Layer):
    """
    A hierarchical encoder that processes a sequence at multiple temporal scales.
    - Level 1: Processes individual frames (short-term).
    - Level 2: Processes pooled frames (medium-term).
    - Level 3: Processes further pooled frames (long-term).
    """
    
    def __init__(self, d_model, num_levels=3, **kwargs):
        super(HierarchicalTemporalEncoder, self).__init__(**kwargs)
        self.num_levels = num_levels
        self.d_model = d_model

        self.level_encoders = [layers.LSTM(d_model, return_sequences=True, name=f'lstm_level_{i}') for i in range(num_levels)]
        
        # Define pooling for different time scales
        self.temporal_pools = [layers.AveragePooling1D(pool_size=2**i) if i > 0 else None for i in range(num_levels)]
        
        self.fusion = layers.Dense(d_model, activation='relu')
    
    def call(self, x):
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]
        
        level_outputs = []
        
        for i, (encoder, pool) in enumerate(zip(self.level_encoders, self.temporal_pools)):
            if pool is not None:
                # Pad to be divisible by pool_size
                pad_size = -tf.shape(x)[1] % pool.pool_size
                x_padded = tf.concat([x, tf.zeros([batch_size, pad_size, tf.shape(x)[-1]])], axis=1)
                x_pooled = pool(x_padded)
            else:
                x_pooled = x
            
            encoded = encoder(x_pooled)
            
            if pool is not None:
                # Upsample back to original resolution and trim
                encoded = tf.repeat(encoded, repeats=pool.pool_size, axis=1)
                encoded = encoded[:, :seq_len, :]
            
            level_outputs.append(encoded)
        
        concatenated = tf.concat(level_outputs, axis=-1)
        fused = self.fusion(concatenated)
        
        return fused


class ImprovedTAPModel(keras.Model):
    """
    An improved Temporal-Aware Path (TAP) model demonstrating several research ideas
    for enhancing long-term dependency modeling in sequence reconstruction tasks.
    
    Improvements:
    1. HierarchicalTemporalEncoder: Captures features at multiple time scales.
    2. TemporalTransformerBlock: Models long-range dependencies explicitly.
    3. MemoryAugmentedModule: Stores and retrieves important "keyframes" or latent states.
    """
    
    def __init__(self, latent_dim, seq_len, memory_size, transformer_heads, output_dim, **kwargs):
        super(ImprovedTAPModel, self).__init__(**kwargs)
        
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.memory_size = memory_size
        self.transformer_heads = transformer_heads
        self.output_dim = output_dim

        self.input_projection = layers.Dense(latent_dim)
        
        self.hierarchical_encoder = HierarchicalTemporalEncoder(d_model=latent_dim)
        
        self.temporal_transformer = TemporalTransformerBlock(
            d_model=latent_dim,
            num_heads=transformer_heads,
            dff=latent_dim * 4
        )
        
        self.memory_module = MemoryAugmentedModule(
            memory_size=memory_size,
            key_dim=latent_dim,
            value_dim=latent_dim
        )
        
        self.latent_fusion = layers.Dense(latent_dim)
        
        self.decoder = keras.Sequential([
            layers.LSTM(latent_dim, return_sequences=True),
            layers.Dense(latent_dim * 2, activation='relu'),
            layers.Dense(output_dim)
        ], name="decoder")
    
    def call(self, x, training=False):
        # Project input to latent dimension
        projected_input = self.input_projection(x)

        # 1. Hierarchical encoding
        hierarchical_features = self.hierarchical_encoder(projected_input)
        
        # 2. Temporal transformer processing
        transformed = self.temporal_transformer(hierarchical_features, training=training)
        
        # 3. Memory retrieval
        global_context = tf.reduce_mean(transformed, axis=1)
        memory_output, _ = self.memory_module(global_context)
        
        # Combine temporal features with retrieved memory
        memory_broadcast = tf.expand_dims(memory_output, 1)
        memory_broadcast = tf.tile(memory_broadcast, [1, self.seq_len, 1])
        
        combined_features = self.latent_fusion(transformed + memory_broadcast)
        
        # Decode back to the original space (reconstruction)
        reconstruction = self.decoder(combined_features, training=training)
        
        return reconstruction
