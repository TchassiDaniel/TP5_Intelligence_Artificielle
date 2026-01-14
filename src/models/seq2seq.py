import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class BahdanauAttention(layers.Layer):
    """
    Bahdanau (Additive) Attention layer for Seq2Seq models.
    """
    
    def __init__(self, units, **kwargs):
        super(BahdanauAttention, self).__init__(**kwargs)
        self.units = units
        self.W1 = layers.Dense(units, name="W1_dense")
        self.W2 = layers.Dense(units, name="W2_dense")
        self.V = layers.Dense(1, name="V_dense")

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config
    
    def call(self, query, values):
        """
        Args:
            query: Decoder hidden state (batch_size, hidden_dim).
            values: Encoder outputs (batch_size, seq_len, hidden_dim).
        
        Returns:
            A tuple containing:
            - context_vector (tf.Tensor): The context vector, shape (batch_size, hidden_dim).
            - attention_weights (tf.Tensor): The attention weights, shape (batch_size, seq_len).
        """
        # query hidden state shape == (batch_size, hidden size)
        # query_with_time_axis shape == (batch_size, 1, hidden size)
        # values shape == (batch_size, max_len, hidden size)
        query_with_time_axis = tf.expand_dims(query, 1)
        
        # score shape == (batch_size, max_len, 1)
        # we get 1 at the last axis because we are applying score to self.V
        score = self.V(tf.nn.tanh(
            self.W1(query_with_time_axis) + self.W2(values)
        ))
        
        # attention_weights shape == (batch_size, max_len, 1)
        attention_weights = tf.nn.softmax(score, axis=1)
        
        # context_vector shape after sum == (batch_size, hidden_size)
        context_vector = attention_weights * values
        context_vector = tf.reduce_sum(context_vector, axis=1)
        
        return context_vector, tf.squeeze(attention_weights, -1)


class Encoder(layers.Layer):
    """
    Encoder part of a Seq2Seq model.
    Uses a Bidirectional LSTM to process the input sequence.
    """
    
    def __init__(self, lstm_units, **kwargs):
        super(Encoder, self).__init__(**kwargs)
        self.lstm_units = lstm_units
        self.lstm = layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=True, return_state=True)
        )

    def get_config(self):
        config = super().get_config()
        config.update({"lstm_units": self.lstm_units})
        return config
    
    def call(self, x):
        output, forward_h, forward_c, backward_h, backward_c = self.lstm(x)
        
        # Concatenate the forward and backward states
        state_h = layers.Concatenate()([forward_h, backward_h])
        state_c = layers.Concatenate()([forward_c, backward_c])
        
        return output, state_h, state_c


class Decoder(layers.Layer):
    """
    Decoder part of a Seq2Seq model.
    Uses an LSTM with cross-attention over the encoder outputs.
    """
    
    def __init__(self, lstm_units, attention_units, output_dim, **kwargs):
        super(Decoder, self).__init__(**kwargs)
        self.lstm_units = lstm_units         
        self.attention_units = attention_units
        # The decoder LSTM needs to match the concatenated state size from the Bi-LSTM encoder
        self.lstm = layers.LSTM(lstm_units * 2, return_sequences=True, return_state=True)
        self.attention = BahdanauAttention(attention_units)
        self.fc = layers.Dense(output_dim)

    def get_config(self):
        config = super().get_config()
        config.update({
            "lstm_units": self.lstm_units,
            "attention_units": self.attention_units,
            "output_dim": self.fc.units,
        })
        return config
    
    def call(self, x, hidden_state, encoder_output):
        """
        Args:
            x: Input for the current timestep, shape (batch_size, 1, input_dim).
            hidden_state: Previous hidden state from the decoder, shape (batch_size, lstm_units * 2).
            encoder_output: The full output sequence from the encoder, shape (batch_size, seq_len, lstm_units * 2).
        """
        # Calculate attention
        context_vector, attention_weights = self.attention(hidden_state, encoder_output)
        
        # Prepare the input for the LSTM cell by concatenating the context vector
        x = tf.concat([tf.squeeze(x, 1), context_vector], axis=-1)
        x = tf.expand_dims(x, 1) # Reshape to (batch_size, 1, features)
        
        # Pass the combined input and previous states to the LSTM
        # Note: Bahdanau attention uses the previous hidden state (h), not the cell state (c) for the query.
        # We pass both states to the LSTM cell itself.
        output, state_h, state_c = self.lstm(x, initial_state=[hidden_state, hidden_state])
        
        # Generate the prediction for the current timestep
        prediction = self.fc(tf.squeeze(output, 1))
        
        return prediction, state_h, attention_weights

class Seq2Seq(keras.Model):
    """
    A complete Sequence-to-Sequence model with Bahdanau Attention.
    This model uses Teacher Forcing during training.
    """
    def __init__(self, lstm_units, attention_units, output_len, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.output_len = output_len
        self.encoder = Encoder(lstm_units)
        self.decoder = Decoder(lstm_units, attention_units, output_dim)

    def call(self, inputs):
        encoder_input, decoder_input = inputs
        
        encoder_output, state_h, _ = self.encoder(encoder_input)
        
        all_outputs = []
        hidden_state = state_h
        
        # Teacher forcing: Use the ground truth as the next input
        for t in range(self.output_len):
            # Get the input for the current timestep
            current_decoder_input = decoder_input[:, t:t+1, :]
            
            # Run one step of the decoder
            prediction, hidden_state, _ = self.decoder(
                current_decoder_input, hidden_state, encoder_output
            )
            
            # Store the prediction
            all_outputs.append(tf.expand_dims(prediction, 1))
            
        # Concatenate all predictions
        return layers.Concatenate(axis=1)(all_outputs)
