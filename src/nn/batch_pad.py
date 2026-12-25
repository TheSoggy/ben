"""Pad model inputs to a few batch sizes, so oneDNN sees a bounded set of shapes.

oneDNN, TensorFlow's CPU kernel library, keeps native memory for every input
shape it has run. BEN calls the models with a new number of samples almost
every time, so a long-running process grew by several GB (2.6 GB to 5.0 GB over
1,000 bids, reported by Jay). Capping the oneDNN primitive cache and the MKL
allocator settings did not help; TF_ENABLE_ONEDNN_OPTS=0 did, but bidding was
13 % slower. Padding the batch up to the next of 4, 5, 6 or 7 times a power of
two keeps memory flat at full speed, and wastes at most 25 % of a call.

The padding rows are zeros and every row is predicted on its own, so the real
rows get exactly the same result.
"""
import numpy as np


def padded_size(n):
    """Smallest of 1..7 or 4, 5, 6, 7 times a power of two that is >= n."""
    if n <= 7:
        return n
    step = 1 << (n.bit_length() - 3)
    return -(-n // step) * step


def pad(x, size, dtype=None):
    """x with zero rows added up to size rows, optionally cast to dtype in one allocation."""
    x = np.asarray(x)
    out_dtype = x.dtype if dtype is None else np.dtype(dtype)
    n = x.shape[0]
    if n == size:
        if x.dtype == out_dtype:
            return x
        return np.asarray(x, dtype=out_dtype)
    out = np.zeros((size,) + x.shape[1:], dtype=out_dtype)
    out[:n] = x
    return out


def _unpad_one_numpy(out, n):
    arr = out.numpy() if hasattr(out, 'numpy') else out
    if getattr(arr, 'ndim', 0) > 0:
        return arr[:n]
    return arr


def unpad_numpy(result, n):
    """Convert TF tensor(s) to numpy and slice the first n rows directly.

    Avoids tf.nest.map_structure and TF eager StridedSlice dispatch overhead.
    A scalar output (e.g. bidder alerts without alert support) is kept as-is.
    """
    if isinstance(result, tuple):
        return tuple(_unpad_one_numpy(out, n) for out in result)
    if isinstance(result, list):
        return [_unpad_one_numpy(out, n) for out in result]
    return _unpad_one_numpy(result, n)


def unpad(result, n):
    """Backward-compatible wrapper around unpad_numpy."""
    return unpad_numpy(result, n)
