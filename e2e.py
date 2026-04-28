from utils import *
import tensorflow as tf


# @tf.function
# def atanh2(input, alpha=1e-7):
#   E1 = 1 + input
#   E1 = tf.clip_by_value(E1, clip_value_min = alpha, clip_value_max = 2-alpha)
#   E2 = 1 - input
#   E2 = tf.clip_by_value(E2, clip_value_min = alpha, clip_value_max = 2-alpha)
#   E = tf.math.log(E1/E2)
#   return E


class E2EModel(tf.keras.Model):
    def __init__(self, encoder, decoder):
        super().__init__()

        self._encoder = encoder
        self._decoder = decoder

    @tf.function()
    def call(self, batch_size, snr_db):
        bits = tf.cast(tf.random.uniform([batch_size, self._decoder.N], 0, 2, tf.int32), dtype=tf.float32)

        codes_all = self._encoder(bits)

        # stack
        # codes_org = codes_all[:, 0::2]
        # codes = codes_all[:, 1::2]
        # codes_ro = tf.stack([codes_org, codes], axis=-1)

        # reshape
        # codes_re = tf.reshape(codes_all, [batch_size, -1, 2])

        symbols = (-1) ** codes_all

        # AWGN Channel
        sig_power = tf.reduce_mean(tf.square(symbols))
        sig_power_db = 10 * tf.math.log(sig_power) / tf.math.log(10.0)

        noise_power_db = sig_power_db - snr_db

        noise_power = 10 ** (noise_power_db / 10)

        y = symbols + tf.sqrt(noise_power) * tf.random.normal(tf.shape(symbols), dtype=tf.float32)

        llr = 2 * y / noise_power
        sse = tf.tanh(llr/2)

        soft_out = self._decoder(sse)
        # see [batch_size, N+2]
        # soft_out [batch_size, N]

        return bits, soft_out


def test_model(model, params):
    snr_low, snr_high, max_batch, block_per_batch, num_target_bit_errors = params

    snr_dbs = tf.expand_dims(tf.range(snr_low, snr_high + 1, dtype=tf.float32), -1)
    num_points = tf.shape(snr_dbs)[0]
    bers = np.zeros(num_points)
    blers = np.zeros(num_points)

    N = model._decoder.N

    for i in range(num_points.numpy()):
        ber = 0
        bler = 0
        bit_error = 0
        num_batch = 0
        for ii in range(max_batch):
            b, sse_hat = model(batch_size = block_per_batch, snr_db = snr_dbs[i])
            b_hat = tf.cast(tf.less(sse_hat, 0), tf.float32)
            num_batch += 1
            ber += compute_ber(b, b_hat).numpy()
            bler += compute_bler(b, b_hat).numpy()
            bit_error += compute_ber(b, b_hat).numpy() * block_per_batch * N
            if np.greater(bit_error, num_target_bit_errors):
                break
        bers[i] = ber / num_batch
        blers[i] = bler / num_batch
        print(f"SNR {snr_dbs[i]}, ber = {bers[i]:.5e}, bler = {blers[i]:.5e}, block_num = {num_batch * block_per_batch:d}")
    return bers, blers


def train_model(model, params):
    loss = tf.keras.losses.BinaryCrossentropy()

    for p in params:
        trian_snr_low, train_snr_high, train_batch_size, lr, train_iter = p
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

        @tf.function()
        def train_step():
            snr_db = tf.random.uniform([train_batch_size, 1], minval=trian_snr_low, maxval=train_snr_high)
            with tf.GradientTape() as tape:
                b, sse_hat = model(batch_size = train_batch_size, snr_db = snr_db)
                p1_hat = (1 - sse_hat)/2
                loss_value = loss(b, p1_hat)
            grads = tape.gradient(loss_value, model.variables)
            optimizer.apply_gradients(zip(grads, model.variables))
            return loss_value

        for i in range(train_iter):
            loss = train_step()
            if i%500==0:
              print(f"Step {i}, loss = {loss.numpy():.6f}")
              bers,blers = test_model(model, [5.0, 5.0, 100, 5000, 5000])
              print(f"ber: {bers}")
              print(f"bler: {blers}")


def train_model_comb_only(model, params):
    loss = tf.keras.losses.BinaryCrossentropy()

    for p in params:
        trian_snr_low, train_snr_high, train_batch_size, lr, train_iter = p
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

        @tf.function()
        def train_step():
            snr_db = tf.random.uniform([train_batch_size, 1], minval=trian_snr_low, maxval=train_snr_high)
            with tf.GradientTape() as tape:
                b, sse_hat = model(batch_size = train_batch_size, snr_db = snr_db)
                p1_hat = (1 - sse_hat)/2
                loss_value = loss(b, p1_hat)

            trainable_variable= model._decoder.combine_mlp.trainable_variables
            grads = tape.gradient(loss_value, trainable_variable)
            optimizer.apply_gradients(zip(grads, trainable_variable))
            return loss_value

        for i in range(train_iter):
            loss = train_step()
            if i%500==0:
              print(f"Step {i}, loss = {loss.numpy():.6f}")
              bers,blers = test_model(model, [5.0, 5.0, 100, 5000, 5000])
              print(f"ber: {bers}")
              print(f"bler: {blers}")