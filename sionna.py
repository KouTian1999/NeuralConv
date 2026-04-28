#
# SPDX-FileCopyrightText: Copyright (c) 2021-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

def bin2int(arr):
    """Convert binary array to integer.

    For example ``arr`` = `[1, 0, 1]` is converted to `5`.

    Input
    -----
        arr: int or float
            An iterable that yields 0's and 1's.

    Output
    -----
        : int
            Integer representation of ``arr``.

    """
    if len(arr) == 0: return None
    return int(''.join([str(x) for x in arr]), 2)


def bin2int_tf(arr):
    """
    Converts binary tensor to int tensor. Binary representation in ``arr``
    is across the last dimension from most significant to least significant.

    For example ``arr`` = `[0, 1, 1]` is converted to `3`.

    Input
    -----
        arr: int or float
            Tensor of  0's and 1's.

    Output
    -----
        : int
            Tensor containing the integer representation of ``arr``.
    """
    len_ = tf.shape(arr)[-1]
    shifts = tf.range(len_-1,-1,-1)

    # (2**len_-1)*arr[0] +... 2*arr[len_-2] + 1*arr[len_-1]
    op = tf.reduce_sum(tf.bitwise.left_shift(arr, shifts), axis=-1)

    return op


def int2bin(num, len_):
    """
    Convert ``num`` of int type to list of length ``len_`` with 0's and 1's.
    ``num`` and ``len_`` have to non-negative.

    For e.g., ``num`` = `5`; `int2bin(num`, ``len_`` =4) = `[0, 1, 0, 1]`.

    For e.g., ``num`` = `12`; `int2bin(num`, ``len_`` =3) = `[1, 0, 0]`.

    Input
    -----
        num: int
            An integer to be converted into binary representation.

        len_: int
            An integer defining the length of the desired output.

    Output
    -----
        : list of int
            Binary representation of ``num`` of length ``len_``.
    """
    assert num >= 0,  "Input integer should be non-negative"
    assert len_ >= 0,  "width should be non-negative"

    bin_ = format(num, f'0{len_}b')
    binary_vals = [int(x) for x in bin_[-len_:]] if len_ else []
    return binary_vals


def int2bin_tf(ints, len_):
    """
    Converts (int) tensor to (int) tensor with 0's and 1's. `len_` should be
    to non-negative. Additional dimension of size `len_` is inserted at end.

    Input
    -----
        ints: int
            Tensor of arbitrary shape `[...,k]` containing integer to be
            converted into binary representation.

        len_: int
            An integer defining the length of the desired output.

    Output
    -----
        : int
            Tensor of same shape as ``ints`` except dimension of length
            ``len_`` is added at the end `[...,k, len_]`. Contains the binary
            representation of ``ints`` of length ``len_``.
    """
    assert len_ >= 0

    shifts = tf.range(len_-1, -1, delta=-1)
    bits = tf.math.floormod(
        tf.bitwise.right_shift(tf.expand_dims(ints, -1), shifts), 2)
    return bits


def polynomial_selector(rate, constraint_length):
    """Returns generator polynomials for given code parameters. The
    polynomials are chosen from [Moon]_ which are tabulated by searching
    for polynomials with best free distances for a given rate and
    constraint length.

    Input
    -----
        rate: float
            Desired rate of the code.
            Currently, only r=1/3 and r=1/2 are supported.

        constraint_length: int
            Desired constraint length of the encoder

    Output
    ------
        : tuple
            Tuple of strings with each string being a 0,1 sequence where
            each polynomial is represented in binary form.

    """

    assert(isinstance(constraint_length, int)),\
        "constraint_length must be int."
    assert(2 < constraint_length < 9),\
        "Unsupported constraint_length."

    assert(rate in (1/2, 1/3)), "Unsupported rate."

    rate_half_dict = {
            3: ('101', '111'), # (5,7)
            4: ('1101', '1011'), # (15, 13)
            5: ('10011', '11011'), # (23, 33) # taken from GSM05.03, 4.1.3
            6: ('110101', '101111'), # (65, 57)
            7: ('1011011', '1111001'), # (133, 171)
            8: ('11100101', '10011111'), # (345, 237)
    }
    rate_third_dict = {
            3: ('101', '111', '111'), # (5,7,7)
            4: ('1011', '1101', '1111'),# (54, 64, 74)
            5: ('10101', '11011', '11111'), # (52, 66, 76)
            6: ('100111', '101011', '111101'), # (47,53,75)
            7: ('1111001','1100101','1011011'), # (554, 744)
            8: ('10010101', '11011001', '11110111') # (452, 662, 756)
    }

    gen_poly_dict = {
            1/2: rate_half_dict,
            1/3: rate_third_dict
    }
    gen_poly = gen_poly_dict[rate][constraint_length]
    return gen_poly


class Trellis(object):
    """Trellis(gen_poly, rsc=True)

    Trellis structure for a given generator polynomial. Defines
    state transitions and output symbols (and bits) for each current
    state and input.

    Parameters
    ----------
        gen_poly: tuple
            Sequence of strings with each string being a 0,1 sequence.
            If `None`, ``rate`` and ``constraint_length`` must be provided. If
            `rsc` is True, then first polynomial will act as denominator for
            the remaining generator polynomials. For e.g., ``rsc`` = `True` and
            ``gen_poly`` = (`111`, `101`, `011`) implies generator matrix equals
            :math:`G(D)=[\\frac{1+D^2}{1+D+D^2}, \\frac{D+D^2}{1+D+D^2}]`.
            Currently Trellis is only implemented for generator matrices of
            size :math:`\\frac{1}{n}`.

        rsc: boolean
            Boolean flag indicating whether the Trellis is recursive systematic
            or not. If `True`, the encoder is recursive systematic in which
            case first polynomial in ``gen_poly`` is used as the feedback
            polynomial. Default is `True`.

    """
    def __init__(self, gen_poly, rsc=True):
        self.rsc=rsc
        self.gen_poly = gen_poly
        self.constraint_length = len(self.gen_poly[0])

        self.conv_k = 1
        self.conv_n = len(self.gen_poly)
        self.ni = 2**self.conv_k
        self.ns = 2**(self.constraint_length-1)
        self._mu = len(gen_poly[0])-1

        if self.rsc:
            self.fb_poly = [int(x) for x in self.gen_poly[0]]
            assert self.fb_poly[0]==1
            assert self.conv_k==1

        #For current state i and input j, state transitions i->to_nodes[i][j]
        self.to_nodes = None

        #For current state i, valid state transitions are from_nodes[i][:]-> i
        self.from_nodes = None

        # Given states i and j, Trellis emits ops[i][j] symbol if neq -1
        self.op_mat = None

        # Given next state as i, trellis emits op_by_tonode[i][:] symbols
        self.op_by_tonode = None

        # Given ip_by_tonode[i][:] bits as input, trellis transitions to State i
        self.ip_by_tonode = None

        self._generate_transitions()

    def _binary_matmul(self, st):
        """
        For a given state st, this method multiplies each generator
        polynomial with st and returns the sum modulo 2 bit as output
        """
        op = np.zeros(self.conv_n, int)
        assert len(st) == len(self.gen_poly[0])
        for i, poly in enumerate(self.gen_poly):
            op_int = sum(int(char)*int(poly[idx]) for idx,char in enumerate(st))
            op[i] = int2bin(op_int % 2, 1)[0]
        return op

    def _binary_vecmul(self, v1, v2):
        """
        For given vectors v1, v2, this method multiplies the two binary vectors
        with each other and returns binary output i.e. sum modulo 2.
        """
        assert len(v1) == len(v2)
        op_int = sum(x*int(v2[idx]) for idx,x in enumerate(v1))
        op = int2bin(op_int, 1)[0]
        return op

    def _generate_transitions(self):
        """Utility method that generates state transitions for different
        input symbols. This depends only on constraint_length and independent
        of the generator polynomials.
        """
        to_nodes = np.full((self.ns, self.ni), -1, int)
        from_nodes = np.full((self.ns, self.ni), -1, int)
        op_mat = np.full((self.ns, self.ns), -1, int)
        ip_by_tonode =  np.full((self.ns, self.ni), -1, int)
        op_by_tonode =  np.full((self.ns, self.ni), -1, int)
        op_by_fromnode =  np.full((self.ns, self.ni), -1, int)

        from_nodes_ctr = np.zeros(self.ns, int)
        for i in range(self.ni):
            ip_bit = int2bin(i, self.conv_k)[0]
            for j in range(self.ns):
                curr_st_bits = int2bin(j, self.constraint_length-1)
                if self.rsc:
                    fb_bit = self._binary_vecmul(curr_st_bits, self.fb_poly[1:])
                    new_bit = int2bin(ip_bit + fb_bit, 1)[0]
                else:
                    new_bit = ip_bit
                state_bits = [new_bit] + curr_st_bits
                j_to = bin2int(state_bits[:-1])

                to_nodes[j][i] = j_to
                from_nodes[j_to][from_nodes_ctr[j_to]] = j

                op_bits = self._binary_matmul(state_bits)
                op_sym = bin2int(op_bits)
                op_mat[j, j_to] = op_sym
                op_by_tonode[j_to, from_nodes_ctr[j_to]] = op_sym
                ip_by_tonode[j_to, from_nodes_ctr[j_to]] = i
                op_by_fromnode[j][i] = op_sym
                from_nodes_ctr[j_to] += 1

        self.to_nodes = tf.convert_to_tensor(to_nodes, dtype=tf.int32)
        self.from_nodes = tf.convert_to_tensor(from_nodes, dtype=tf.int32)
        self.op_mat = tf.convert_to_tensor(op_mat, dtype=tf.int32)
        self.ip_by_tonode = tf.convert_to_tensor(ip_by_tonode, dtype=tf.int32)
        self.op_by_tonode = tf.convert_to_tensor(op_by_tonode, dtype=tf.int32)
        self.op_by_fromnode = tf.convert_to_tensor(
            op_by_fromnode, dtype=tf.int32)


class ConvEncoder(Layer):
    # pylint: disable=line-too-long
    r"""ConvEncoder(gen_poly=None, rate= 1/2, constraint_length=3, rsc=False, terminate=False, output_dtype=tf.float32, **kwargs)

    Encodes an information binary tensor to a convolutional codeword. Currently,
    only generator polynomials for codes of rate=1/n for n=2,3,4,... are allowed.

    The class inherits from the Keras layer class and can be used as layer in a
    Keras model.

    Parameters
    ----------
        gen_poly: tuple
            Sequence of strings with each string being a 0,1 sequence. If
            `None`, ``rate`` and ``constraint_length`` must be provided.

        rate: float
            Valid values are 1/3 and 0.5. Only required if ``gen_poly`` is
            `None`.

        constraint_length: int
            Valid values are between 3 and 8 inclusive. Only required if
            ``gen_poly`` is `None`.

        rsc: boolean
            Boolean flag indicating whether the Trellis generated is recursive
            systematic or not. If `True`, the encoder is recursive-systematic.
            In this case first polynomial in ``gen_poly`` is used as the
            feedback polynomial. Defaults to `False`.

        terminate: boolean
            Encoder is terminated to all zero state if `True`.
            If terminated, the `true` rate of the code is slightly lower than
            ``rate``.

        output_dtype: tf.DType
            Defaults to `tf.float32`. Defines the output datatype of the layer.

    Input
    -----
        inputs : [...,k], tf.float32
            2+D tensor containing the information bits where `k` is the
            information length

    Output
    ------
        : [...,k/rate], tf.float32
            2+D tensor containing the encoded codeword for the given input
            information tensor where `rate` is
            :math:`\frac{1}{\textrm{len}\left(\textrm{gen_poly}\right)}`
            (if ``gen_poly`` is provided).

    Note
    ----
        The generator polynomials from [Moon]_ are available for various
        rate and constraint lengths. To select them, use the ``rate`` and
        ``constraint_length`` arguments.

        In addition, polynomials for any non-recursive convolutional encoder
        can be given as input via ``gen_poly`` argument. Currently, only
        polynomials with rate=1/n are supported. When the ``gen_poly`` argument
        is given, the ``rate`` and ``constraint_length`` arguments are ignored.

        Various notations are used in the literature to represent the generator
        polynomials for convolutional codes. In [Moon]_, the octal digits
        format is primarily used. In the octal format, the generator polynomial
        `10011` corresponds to 46. Another widely used format
        is decimal notation with MSB. In this notation, polynomial `10011`
        corresponds to 19. For simplicity, the
        :class:`~sionna.fec.conv.encoding.ConvEncoder` only accepts the bit
        format i.e. `10011` as ``gen_poly`` argument.

        Also note that ``constraint_length`` and ``memory`` are two different
        terms often used to denote the strength of a convolutional code. In this
        sub-package, we use ``constraint_length``. For example, the
        polynomial `10011` has a ``constraint_length`` of 5, however its
        ``memory`` is only 4.

        When ``terminate`` is `True`, the true rate of the convolutional
        code is slightly lower than ``rate``. It equals
        :math:`\frac{r*k}{k+\mu}` where `r` denotes ``rate`` and
        :math:`\mu` is ``constraint_length`` - 1. For example when
        ``terminate`` is `True`, ``k=100``,
        :math:`\mu=4` and ``rate`` =0.5, true rate equals
        :math:`\frac{0.5*100}{104}=0.481`.
    """

    def __init__(self,
                 gen_poly=None,
                 rate=None,
                 constraint_length=None,
                 rsc=False,
                 terminate=False,
                 output_dtype=tf.float32,
                 **kwargs):

        super().__init__(**kwargs)

        if gen_poly is not None:
            assert all(isinstance(poly, str) for poly in gen_poly), \
                "Each element of gen_poly must be a string."
            assert all(len(poly)==len(gen_poly[0]) for poly in gen_poly), \
                "Each polynomial must be of same length."
            assert all(all(
                char in ['0','1'] for char in poly) for poly in gen_poly),\
                "Each Polynomial must be a string of 0/1 s."
            self._gen_poly = gen_poly
        else:
            valid_rates = (1/2, 1/3)
            valid_constraint_length = (3, 4, 5, 6, 7, 8)

            assert constraint_length in valid_constraint_length, \
                "Constraint length must be between 3 and 8."
            assert rate in valid_rates, \
                "Rate must be 1/3 or 1/2."
            self._gen_poly = polynomial_selector(rate, constraint_length)

        self._rsc = rsc
        self._terminate = terminate

        self._coderate_desired = 1/len(self.gen_poly)
        # Differ when terminate is True
        self._coderate = self._coderate_desired

        self._trellis = Trellis(self.gen_poly,rsc=self._rsc)
        self._mu = self.trellis._mu

        # conv_k denotes number of input bit streams.
        # Only 1 allowed in current implementation
        self._conv_k = self._trellis.conv_k

        # conv_n denotes number of output bits for conv_k input bits
        self._conv_n = self._trellis.conv_n

        self._ni = 2**self._conv_k
        self._no  = 2**self._conv_n
        self._ns = self._trellis.ns

        self._k = None
        self._n = None
        self.output_dtype = output_dtype

    #########################################
    # Public methods and properties
    #########################################

    @property
    def gen_poly(self):
        """Generator polynomial used by the encoder"""
        return self._gen_poly

    @property
    def coderate(self):
        """Rate of the code used in the encoder"""
        if self.terminate and self._k is None:
            print("Note that, due to termination, the true coderate is lower "\
                  "than the returned design rate. "\
                  "The exact true rate is dependent on the value of k and "\
                  "hence cannot be computed before the first call().")
        elif self.terminate and self._k is not None:
            term_factor = self._k/(self._k + self._mu)
            self._coderate = self._coderate_desired*term_factor
        return self._coderate

    @property
    def trellis(self):
        """Trellis object used during encoding"""
        return self._trellis

    @property
    def terminate(self):
        """Indicates if the convolutional encoder is terminated"""
        return self._terminate

    @property
    def k(self):
        """Number of information bits per codeword"""
        if self._k is None:
            print("Note: The value of k cannot be computed before the first " \
                  "call().")
        return self._k

    @property
    def n(self):
        """Number of codeword bits"""
        if self._n is None:
            print("Note: The value of n cannot be computed before the first " \
                  "call().")
        return self._n

    #########################
    # Keras layer functions
    #########################

    def build(self, input_shape):
        """Build layer and check dimensions.

        Args:
            input_shape: shape of input tensor (...,k).
        """
        self._k = input_shape[-1]
        self._n = int(self._k/self.coderate)

        # num_syms denote number of encoding periods or state transitions.
        # different from _k when _conv_k > 1.
        self.num_syms = int(self._k//self._conv_k)

    @tf.function
    def call(self, inputs):
        """Convolutional code encoding function.

        Args:
            inputs (tf.float32): Information tensor of shape `[...,k]`.

        Returns:
            `tf.float32`: Encoded codeword tensor of shape `[...,n]`.
        """
        tf.debugging.assert_greater(tf.rank(inputs), 1)

        if inputs.shape[-1] != self._k:
            self.build(inputs.shape)

        msg = tf.cast(inputs, tf.int32)
        output_shape = msg.get_shape().as_list()
        output_shape[0] = -1 # overwrite batch dim (can be none in keras)
        output_shape[-1] = self._n # assign n to the last dim

        msg_reshaped = tf.reshape(msg, [-1, self._k])
        term_syms = int(self._mu) if self._terminate else 0

        prev_st = tf.zeros([tf.shape(msg_reshaped)[0]], tf.int32)
        ta = tf.TensorArray(tf.int32, size=self.num_syms, dynamic_size=False)

        idx_offset = range(0, self._conv_k)
        for idx in tf.range(0, self._k, self._conv_k):
            msg_bits_idx = tf.gather(msg_reshaped,
                                     idx + idx_offset,
                                     axis=-1)

            msg_idx = bin2int_tf(msg_bits_idx)

            indices = tf.stack([prev_st, msg_idx], -1)
            new_st = tf.gather_nd(self._trellis.to_nodes, indices=indices)

            idx_syms = tf.gather_nd(self._trellis.op_mat,
                                    tf.stack([prev_st, new_st], -1))
            idx_bits = int2bin_tf(idx_syms, self._conv_n)
            ta = ta.write(idx//self._conv_k, idx_bits)
            prev_st = new_st
        cw = tf.concat(tf.unstack(ta.stack()), axis=1)

        ta_term = tf.TensorArray(tf.int32, size=term_syms, dynamic_size=False)
        # Termination
        if self._terminate:
            if self._rsc:
                fb_poly = tf.constant([int(x) for x in self.gen_poly[0][1:]])
                fb_poly_tiled = tf.tile(
                        tf.expand_dims(fb_poly,0),[tf.shape(prev_st)[0],1])

            for idx in tf.range(0, term_syms, self._conv_k):
                prev_st_bits = int2bin_tf(prev_st, self._mu)
                if self._rsc:
                    msg_idx = tf.math.reduce_sum(
                                        tf.multiply(fb_poly_tiled, prev_st_bits),-1)
                    msg_idx = tf.squeeze(int2bin_tf(msg_idx,1),-1)
                else:
                    msg_idx = tf.zeros((tf.shape(prev_st)[0],), dtype=tf.int32)

                indices = tf.stack([prev_st, msg_idx], -1)
                new_st = tf.gather_nd(self._trellis.to_nodes, indices=indices)
                idx_syms = tf.gather_nd(self._trellis.op_mat,
                                        tf.stack([prev_st, new_st], -1))
                idx_bits = int2bin_tf(idx_syms, self._conv_n)
                ta_term = ta_term.write(idx//self._conv_k, idx_bits)
                prev_st = new_st

            term_bits = tf.concat(tf.unstack(ta_term.stack()), axis=1)
            cw = tf.concat([cw, term_bits], axis=-1)

        cw = tf.cast(cw, self.output_dtype)
        cw_reshaped = tf.reshape(cw, output_shape)

        return cw_reshaped
