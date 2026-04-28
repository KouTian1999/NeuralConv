import tensorflow as tf
from tensorflow.keras import layers


# Cell type: 'all' 'reg'
# Cell out: 'yt' 'St' 'Sminus' 'Standminus' 'ALLt' 'ALLminus' 'ALLtandminus'
# When cell type is 'reg', cell out can only be chosed from 'St' 'Sminus' 'Standminus'



class RNNCellv7(tf.keras.layers.Layer):
    def __init__(self,
                 hidden_dim,
                 reg_dim,
                 y_dim=1,
                 out='yt',
                 **kwargs):
        super(RNNCellv7, self).__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.reg_dim = reg_dim
        self.out = out

        if out == 'yt':
            self.output_dim = y_dim
        elif out == 'St' or 'Sminus':
            self.output_dim = reg_dim * 2
        elif self.out == 'Standminus':
            self.output_dim = reg_dim * 4
        elif out == 'ALLt' or 'ALLminus':
            self.output_dim = reg_dim * 2 + y_dim
        elif self.out == 'ALLtandminus':
            self.output_dim = reg_dim * 4 + y_dim

        self.y_mlp = tf.keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(y_dim, activation='tanh'),
        ])

        self.s1_mlp = tf.keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(reg_dim, activation='tanh'),
        ])

        self.s2_mlp = tf.keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(reg_dim, activation='tanh'),
        ])


    @property
    def state_size(self):
        return [self.reg_dim, self.reg_dim]  # h^1_t, h^2_t

    @property
    def output_size(self):
        return self.output_dim  # y_t 的维度

    def call(self, inputs, states):
        x_t = inputs  # 当前时间步的输入
        s1_minus, s2_minus = states  # 上一时间步的隐藏状态

        feature = tf.concat([x_t, s1_minus, s2_minus], axis=-1)

        # s1_feature = tf.concat([x_t, s1_minus, s2_minus], axis=-1)
        s1 = self.s1_mlp(feature)

        # s2_feature = tf.concat([x_t, s1_minus, s2_minus], axis=-1)
        s2 = self.s2_mlp(feature)

        y_feature = tf.concat([x_t, s1, s2], axis=-1)
        y_t = self.y_mlp(y_feature)

        new_states = [s1, s2]

        if self.out == 'yt':
            out = y_t
        elif self.out == 'Sminus':
            out = tf.concat([s1_minus, s2_minus], axis=-1)
        elif self.out == 'St':
            out = tf.concat([s1, s2], axis=-1)
        elif self.out == 'Standminus':
            out = tf.concat([s1_minus, s2_minus, s1, s2], axis=-1)
        elif self.out == 'ALLminus':
            out = tf.concat([y_t, s1_minus, s2_minus], axis=-1)
        elif self.out == 'ALLt':
            out = tf.concat([y_t, s1, s2], axis=-1)
        elif self.out == 'ALLtandminus':
            out = tf.concat([y_t, s1_minus, s2_minus, s1, s2], axis=-1)

        return out, new_states



class RegRNNCellv7(tf.keras.layers.Layer):
    def __init__(self,
                 hidden_dim,
                 reg_dim,
                 y_dim=1,
                 out='St',
                 **kwargs):
        super(RegRNNCellv7, self).__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.reg_dim = reg_dim
        self.out = out

        if out == 'St' or 'Sminus':
            self.output_dim = reg_dim * 2
        elif self.out == 'Standminus':
            self.output_dim = reg_dim * 4


        self.s1_mlp = tf.keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(reg_dim, activation='tanh'),
        ])

        self.s2_mlp = tf.keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(reg_dim, activation='tanh'),
        ])


    @property
    def state_size(self):
        return [self.reg_dim, self.reg_dim]  # h^1_t, h^2_t

    @property
    def output_size(self):
        return self.output_dim  # y_t 的维度

    def call(self, inputs, states):
        x_t = inputs  # 当前时间步的输入
        s1_minus, s2_minus = states  # 上一时间步的隐藏状态

        feature = tf.concat([x_t, s1_minus, s2_minus], axis=-1)

        # s1_feature = tf.concat([x_t, s1_minus, s2_minus], axis=-1)
        s1 = self.s1_mlp(feature)

        # s2_feature = tf.concat([x_t, s1_minus, s2_minus], axis=-1)
        s2 = self.s2_mlp(feature)

        new_states = [s1, s2]

        if self.out == 'Sminus':
            out = tf.concat([s1_minus, s2_minus], axis=-1)
        elif self.out == 'St':
            out = tf.concat([s1, s2], axis=-1)
        elif self.out == 'Standminus':
            out = tf.concat([s1_minus, s2_minus, s1, s2], axis=-1)

        return out, new_states


class ODRnnDecv7(tf.keras.layers.Layer):
    def __init__(self,
                 N,
                 hidden_dim,
                 reg_dim,
                 output_dim,
                 direction='forward',
                 **kwargs):
        super(ODRnnDecv7, self).__init__(**kwargs)
        self.N = N
        self.cell = RNNCellv7(hidden_dim,
                              reg_dim,
                              output_dim)
        self.rnn = tf.keras.layers.RNN(self.cell, return_sequences=True)
        self.direction = direction

    def call(self, inputs):
        # inputs: [batch_size, (N+2)*2]

        batch_size = tf.shape(inputs)[0]

        inputs = tf.reshape(inputs, [batch_size, -1, 2])

        if self.direction == 'backward':
            inputs = tf.reverse(inputs, axis=[1])

        # 初始化隐藏状态 h^1_0 和 h^2_0
        initial_state = [
            tf.ones([batch_size, self.cell.reg_dim]),
            tf.ones([batch_size, self.cell.reg_dim]),
        ]
        outputs = self.rnn(inputs, initial_state=initial_state)

        outputs = tf.squeeze(outputs, axis=-1)

        if self.direction == 'backward':
            outputs = tf.reverse(outputs, axis=[1])
        return outputs[:, :self.N]


class DNNCombShare(tf.keras.layers.Layer):
    def __init__(self,
                 N,
                 hidden_dim,
                 reg_dim,
                 y_dim,
                 dec_out,
                 comb_nn_dim,
                 act='relu',
                 cell='all',
                 **kwargs):
        super(DNNCombShare, self).__init__(**kwargs)
        self.N = N
        if cell == 'all':
            self.cell = RNNCellv7(hidden_dim,
                              reg_dim,
                              y_dim,
                              dec_out)
        elif cell == 'reg':
            self.cell = RegRNNCellv7(hidden_dim,
                                     reg_dim,
                                     y_dim,
                                     dec_out)
        self.od_dec = tf.keras.layers.RNN(self.cell, return_sequences=True)

        self.combine_mlp = tf.keras.Sequential([
            layers.Dense(comb_nn_dim, activation=act),
            layers.Dense(comb_nn_dim, activation=act),
            layers.Dense(1, activation='tanh'),
        ])

    def call(self, inputs):
        # inputs: [batch_size, (N+2)*2]

        batch_size = tf.shape(inputs)[0]

        inputs = tf.reshape(inputs, [batch_size, -1, 2])

        # 初始化隐藏状态 h^1_0 和 h^2_0
        initial_state = [
            tf.ones([batch_size, self.cell.reg_dim]),
            tf.ones([batch_size, self.cell.reg_dim]),
        ]

        ff_outs = self.od_dec(inputs, initial_state=initial_state)

        inputs_r = tf.reverse(inputs, axis=[1])
        fb_outs_r = self.od_dec(inputs_r, initial_state=initial_state)
        fb_outs = tf.reverse(fb_outs_r, axis=[1])

        outputs = self.combine_mlp(tf.concat([inputs, ff_outs, fb_outs], axis=-1))

        outputs = tf.squeeze(outputs, axis=-1)

        return outputs[:, :self.N]



class DNNComb(tf.keras.layers.Layer):
    def __init__(self,
                 N,
                 hidden_dim,
                 reg_dim,
                 y_dim,
                 dec_out,
                 comb_nn_dim,
                 act='relu',
                 cell='all',
                 **kwargs):
        super(DNNComb, self).__init__(**kwargs)
        self.N = N
        if cell == 'all':
            self.cell_for = RNNCellv7(hidden_dim,
                              reg_dim,
                              y_dim,
                              dec_out)
            self.cell_back = RNNCellv7(hidden_dim,
                                  reg_dim,
                                  y_dim,
                                  dec_out)
        elif cell == 'reg':
            self.cell_for = RegRNNCellv7(hidden_dim,
                                     reg_dim,
                                     y_dim,
                                     dec_out)
            self.cell_back = RegRNNCellv7(hidden_dim,
                                     reg_dim,
                                     y_dim,
                                     dec_out)
        self.dec_for = tf.keras.layers.RNN(self.cell_for, return_sequences=True)
        self.dec_back = tf.keras.layers.RNN(self.cell_back, return_sequences=True)

        self.combine_mlp = tf.keras.Sequential([
            layers.Dense(comb_nn_dim, activation=act),
            layers.Dense(comb_nn_dim, activation=act),
            layers.Dense(1, activation='tanh'),
        ])

    def call(self, inputs):
        # inputs: [batch_size, (N+2)*2]

        batch_size = tf.shape(inputs)[0]

        inputs = tf.reshape(inputs, [batch_size, -1, 2])

        # 初始化隐藏状态 h^1_0 和 h^2_0
        initial_state = [
            tf.ones([batch_size, self.cell_for.reg_dim]),
            tf.ones([batch_size, self.cell_for.reg_dim]),
        ]

        ff_outs = self.dec_for(inputs, initial_state=initial_state)

        inputs_r = tf.reverse(inputs, axis=[1])
        fb_outs_r = self.dec_back(inputs_r, initial_state=initial_state)
        fb_outs = tf.reverse(fb_outs_r, axis=[1])

        outputs = self.combine_mlp(tf.concat([inputs, ff_outs, fb_outs], axis=-1))

        outputs = tf.squeeze(outputs, axis=-1)

        return outputs[:, :self.N]