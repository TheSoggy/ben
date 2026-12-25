"""
ONNX Runtime based BidInfo model.
Drop-in replacement for bid_info_tf2.py with faster inference.
"""

import numpy as np
from nn.timing import ModelTimer
from nn.onnx_config import create_session, run_session


class BidInfo:
    """ONNX-based bidding info model - API compatible with bid_info_tf2.BidInfo"""

    def __init__(self, model_path, cache_key=None):
        self.model_path = model_path
        self.session = create_session(model_path, cache_key=cache_key)
        self.input_name = self.session.get_inputs()[0].name

    def pred_fun(self, x):
        with ModelTimer.time_call('bidinfo'):
            x_input = np.asarray(x, dtype=np.float32)
            results = run_session(self.session, {self.input_name: x_input})
        return results[0], results[1]
