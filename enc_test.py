import tensorflow as tf
from sionna import *

encoder = ConvEncoder(gen_poly=['111', '101'],
                          rsc=True,
                          terminate=False)

batch_size = 1
N = 10

#bits = tf.cast(tf.random.uniform([batch_size, N], 0, 2, tf.int32), dtype=tf.float32)
bits = tf.constant([[1, 1, 0, 0, 0, 1, 1, 0, 1, 0]], dtype=tf.float32)

codes_all = encoder(bits)

        # stack
# codes_org = codes_all[:, 0::2]
# codes = codes_all[:, 1::2]
# codes_ro = tf.stack([codes_org, codes], axis=-1)
#
# print(tf.reduce_all(tf.equal(bits, codes_org[:, :N])))

# reshape
codes_re = tf.reshape(codes_all, [batch_size, -1, 2])

print(bits)
print(codes_all)
print(codes_re)

# print(tf.reduce_all(tf.equal(codes_re, codes_ro)))