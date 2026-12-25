"""
ONNX Runtime based BatchPlayer model.
Drop-in replacement for player_tf2.py with faster inference.
"""

import numpy as np
from nn.timing import ModelTimer
from nn.onnx_config import create_session, run_session


class BatchPlayer:
    """ONNX-based card player model - API compatible with player_tf2.BatchPlayer"""

    def __init__(self, name, model_path, cache_key=None):
        self.name = name
        self.model_path = model_path
        self.session = create_session(model_path, cache_key=cache_key)
        self.input_name = self.session.get_inputs()[0].name

    def pred_fun(self, x):
        with ModelTimer.time_call(f'player_{self.name}'):
            x_input = np.asarray(x, dtype=np.float32)
            result = run_session(self.session, {self.input_name: x_input})
        return result[0]

    def next_cards_softmax(self, x):
        with ModelTimer.time_call(f'player_{self.name}'):
            x_input = np.asarray(x, dtype=np.float32)
            result = run_session(self.session, {self.input_name: x_input})
        return result[0][:, -1, :]
