"""
ONNX Runtime based Bidder model.
Drop-in replacement for bidder_tf2.py with faster inference.
"""

import numpy as np
from nn.timing import ModelTimer
from nn.onnx_config import create_session, run_session


class Bidder:
    """ONNX-based bidding model - API compatible with bidder_tf2.Bidder"""

    def __init__(self, name, model_path, alert_supported, cache_key=None):
        self.alert_supported = alert_supported
        self.name = name
        self.model_path = model_path
        self.session = create_session(model_path, cache_key=cache_key)
        self.input_name = self.session.get_inputs()[0].name

    def pred_fun_seq(self, x):
        with ModelTimer.time_call('bidder'):
            x_input = np.asarray(x, dtype=np.float32)
            result = run_session(self.session, {self.input_name: x_input})
            bids = result[0]
        alerts = np.zeros_like(bids[:, :, :1]) if self.alert_supported else 0
        return bids, alerts
