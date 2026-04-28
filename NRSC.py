import tensorflow as tf
from tensorflow.keras.layers import GRU, LSTM, Dense
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import Bidirectional, TimeDistributed


def NRSCDecoder(x, is_training=False, layer='gru', direction='bidirectional',
                num_layers=2, hidden_units=400, dropout=0.5):
    """Definition of Neural Network Decoder for rate-1/2 (2 parity bits/ message bit)
    Recursive Systematic Convolutional Codes, aka "N-RSC" Decoder.

    Args:
        x: - tf.Tensor - shape [batch, sequence_length, 2] represents the noisy signals.
        is_training: - a boolean
        layer: str - type of rnn layer (only 'gru' or 'lstm')
        direction: str 'bidirectional' or 'unidirectional'
        num_layers - int - number of hidden layers
        hidden_units: int - number of hidden units per layer
        dropout: -float - drop out rate during training

    Returns:
        x - tf. Tensor - shape [batch, sequence_length, 1] decoded output

    Raise:
        ValueError: if `layer` or `direction` is invalid input
    """
    for _ in range(num_layers):
        if layer == 'gru':
            # Configure GRU to behave like TF1 version
            inner_layer = GRU(
                units=hidden_units,
                return_sequences=True,
                trainable=is_training,
                dropout=0.0,  # Use separate dropout options
                recurrent_dropout=dropout,
                reset_after=False,  # This is the key parameter for TF1 compatibility
                implementation=1,  # Use implementation 1 which is closer to TF1 behavior
                recurrent_initializer='orthogonal',  # TF1 default initializer
                kernel_initializer='glorot_uniform',  # TF1 default initializer
                use_bias=True  # Match TF1 default
            )
        elif layer == 'lstm':
            # Configure LSTM to behave like TF1 version
            inner_layer = LSTM(
                units=hidden_units,
                return_sequences=True,
                trainable=is_training,
                dropout=0.0,
                recurrent_dropout=dropout,
                implementation=1,  # Use implementation 1 which is closer to TF1 behavior
                unit_forget_bias=True,  # TF1 default
                recurrent_initializer='orthogonal',  # TF1 default initializer
                kernel_initializer='glorot_uniform',  # TF1 default initializer
                use_bias=True  # Match TF1 default
            )
        else:
            raise ValueError('Invalid `layer` parameter'
                             '(only GRU or LSTM).')

        if direction == 'bidirectional':
            x = Bidirectional(inner_layer)(x)
        elif direction == 'unidirectional':
            x = inner_layer(x)
        else:
            raise ValueError('Invalid `direction` parameter'
                             '(only bidirectional or unidirectional).')

        x = BatchNormalization(trainable=is_training)(x)

    x = TimeDistributed(Dense(
        units=1,
        activation='sigmoid',
        trainable=is_training))(x)

    return x


# Construct Neural Decoder
# Network Architectures
NUM_LAYERS = 2
NUM_HIDDEN_UNITS = 800

# Hyper-parameters for training
BATCH_SIZE = 500
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.75

inputs = tf.keras.Input(shape=(None, 2))
outputs = NRSCDecoder(
    inputs,
    is_training=True,
    layer='lstm',
    direction='bidirectional',
    num_layers=NUM_LAYERS,
    hidden_units=NUM_HIDDEN_UNITS,
    dropout=DROPOUT_RATE)

model = tf.keras.Model(inputs, outputs)

# Set up training with explicitly defined optimizer for better control
optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()
print(f"Total trainable parameters: {model.count_params()}")