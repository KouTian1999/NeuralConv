import numpy as np
import tensorflow as tf
from e2e import *
from sionna import *
from dec_od_v7 import *


def main():
    constrain = 3  # Constraint length
    feedforward = [5]  # Feedforward polynomial in octal
    feedback = [7]  # Feedback polynomial in octal

    encoder = ConvEncoder(gen_poly=['111', '101'],
                          rsc=True,
                          terminate=True)
    # decoder = ODRnnDecv8(N=64,
    #                    hidden_dim=40,
    #                    reg_dim=5,
    #                    output_dim=1)

    # decoder = DNNCombShare(N=64,
    #                        hidden_dim=24,
    #                        reg_dim=5,
    #                        y_dim=1,
    #                        dec_out='ALL',
    #                        comb_nn_dim=40
    #                        )

    decoder = DNNComb(N=64,
                           hidden_dim=24,
                           reg_dim=2,
                           y_dim=1,
                           dec_out='Standminus',
                           comb_nn_dim=40,
                           act='relu',
                           cell='reg'
                           )

    e2e_model = E2EModel(encoder, decoder)

    e2e_model(batch_size=1, snr_db=1.)  # call model once to init
    e2e_model.summary(expand_nested=True)

    train_params = [
        # low snr, high snr, batch_size, learning_rate, num_iter
        [2.0, 6.0, 2000, 1e-2, 500 * 50]
    ]
    # print('Train params:', train_params, '\n')
    train_model(e2e_model, train_params)
    test_model(e2e_model, [2.0, 6.0, 100000, 10000, 10000])
    # e2e_model.save_weights('./models/for_1')

    # train_params = [
    #     # low snr, high snr, batch_size, learning_rate, num_iter
    #     [4.0, 9.0, 2000, 1e-3, 500 * 50]
    # ]
    # # print('Train params:', train_params, '\n')
    # train_model(e2e_model, train_params)
    # test_model(e2e_model, [4.0, 9.0, 100000, 10000, 10000])
    # e2e_model.save_weights('./models/for_2')


if __name__ == "__main__":
    main()
