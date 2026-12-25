"""
ONNX Runtime based Leader model for opening lead prediction.
Drop-in replacement for leader_tf2.py.
"""

import numpy as np
from nn.timing import ModelTimer
from nn.onnx_config import create_session, run_session


class Leader:
    """ONNX-based opening lead model - API compatible with leader_tf2.Leader"""

    def __init__(self, model_path, cache_key=None):
        self.model_path = model_path
        self.session = create_session(model_path, cache_key=cache_key)
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

    def pred_fun(self, x, b):
        with ModelTimer.time_call('leader'):
            x_input = np.asarray(x, dtype=np.float32)
            b_input = np.asarray(b, dtype=np.float32)
            result = run_session(
                self.session,
                {'X_input': x_input, 'B_input': b_input},
                output_names=self.output_names,
            )
        return result[0]


Leader.pred_fun_tf = Leader.pred_fun
