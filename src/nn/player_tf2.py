import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from nn.timing import ModelTimer
from nn.batch_pad import padded_size, pad, unpad_numpy

class BatchPlayer:

    def __init__(self, name, model_path):
        self.name = name
        self.model_path = model_path
        self.model = self.load_model()

    def load_model(self):
        return load_model(self.model_path, compile=False)

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, None, 298], dtype=tf.float16)])
    def pred_fun_tf(self, x):
        return self.model(x, training=False)

    def pred_fun(self, x):
        n = len(x)
        with ModelTimer.time_call(f'player_{self.name}'):
            card_logit = unpad_numpy(self.pred_fun_tf(pad(x, padded_size(n), np.float16)), n)
        return card_logit

    def next_cards_softmax(self, x):
        n = len(x)
        with ModelTimer.time_call(f'player_{self.name}'):
            result = unpad_numpy(self.pred_fun_tf(pad(x, padded_size(n), np.float16)), n)[:, -1, :]
        return result
