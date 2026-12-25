"""Convert BEN 892ffb7f (.keras) models directly to native ONNX (opset 14).

Uses native ONNX LSTM operators (instead of tf2onnx's unrolled Loop + fp16 Cast
subgraphs) and folds BatchNormalization affine transforms into the following
LSTM or Dense weights at export time. Requires zero external converter packages
(only keras, numpy, onnxruntime for verification).

Usage:
    python scripts/convert_keras_to_native_onnx.py
"""

from __future__ import annotations

import os
import sys
import time
import struct
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Add src/ to path for nn.keras_compat
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import tensorflow as tf
from nn.keras_compat import load_model
import onnxruntime as ort


# ---------------------------------------------------------------------------
# Minimal ONNX protobuf wire-format encoder (opset 14, IR v8)
# ---------------------------------------------------------------------------

def _varint(v: int) -> bytes:
    out = bytearray()
    if v < 0:
        v += 1 << 64
    while v > 0x7F:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _fv(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _fb(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _fs(field_num: int, text: str) -> bytes:
    return _fb(field_num, text.encode("utf-8"))


def make_tensor(name: str, arr: np.ndarray) -> bytes:
    if arr.dtype == np.int64:
        arr = np.ascontiguousarray(arr, dtype=np.int64)
        elem_type = 7  # TensorProto.INT64
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        elem_type = 1  # TensorProto.FLOAT
    b = bytearray()
    for d in arr.shape:
        b += _fv(1, int(d))
    b += _fv(2, elem_type)
    b += _fs(8, name)
    b += _fb(9, arr.tobytes())
    return bytes(b)


def attr_int(name: str, val: int) -> bytes:
    return _fs(1, name) + _fv(3, val) + _fv(20, 2)  # AttributeProto.INT


def attr_ints(name: str, vals: list[int]) -> bytes:
    b = _fs(1, name) + _fv(20, 7)  # AttributeProto.INTS
    for v in vals:
        b += _fv(8, v)
    return bytes(b)


def make_node(op_type: str, inputs: list[str], outputs: list[str], name: str = "", attrs: list[bytes] = ()) -> bytes:
    b = bytearray()
    for i in inputs:
        b += _fs(1, i)
    for o in outputs:
        b += _fs(2, o)
    if name:
        b += _fs(3, name)
    b += _fs(4, op_type)
    for a in attrs:
        b += _fb(5, a)
    return bytes(b)


def make_value_info(name: str, shape: list[int | str], elem_type: int = 1) -> bytes:
    sb = bytearray()
    for d in shape:
        dim = _fv(1, d) if isinstance(d, int) else _fs(2, str(d))
        sb += _fb(1, dim)
    tensor_type = _fv(1, elem_type) + _fb(2, bytes(sb))
    return _fs(1, name) + _fb(2, _fb(1, tensor_type))


def make_model(
    nodes: list[bytes],
    initializers: list[bytes],
    inputs: list[bytes],
    outputs: list[bytes],
    graph_name: str = "ben_native",
    opset: int = 14,
) -> bytes:
    g = bytearray()
    for n in nodes:
        g += _fb(1, n)
    g += _fs(2, graph_name)
    for init in initializers:
        g += _fb(5, init)
    for inp in inputs:
        g += _fb(11, inp)
    for out in outputs:
        g += _fb(12, out)
    opset_import = _fs(1, "") + _fv(2, opset)
    return _fv(1, 8) + _fb(7, bytes(g)) + _fb(8, opset_import)


# ---------------------------------------------------------------------------
# Keras Functional / Sequential -> Native ONNX converter
# ---------------------------------------------------------------------------

def _reorder_lstm_gates(mat: np.ndarray, axis: int) -> np.ndarray:
    """Keras LSTM gate order (i, f, c, o) -> ONNX LSTM gate order (i, o, f, c)."""
    i, f, c, o = np.split(mat, 4, axis=axis)
    return np.concatenate([i, o, f, c], axis=axis)


def _emit_dense(
    nodes: list[bytes],
    inits: list[bytes],
    inp: str,
    out_name: str,
    W: np.ndarray,
    b: np.ndarray,
    activation: str,
    idx: int,
    pending_bn: tuple[np.ndarray, np.ndarray] | None = None,
) -> str:
    W64 = W.astype(np.float64)
    b64 = b.astype(np.float64)
    if pending_bn is not None:
        s64, o64 = pending_bn
        b64 = b64 + o64 @ W64
        W64 = s64[:, None] * W64

    wn, bn = f"dense_W_{idx}", f"dense_b_{idx}"
    inits.append(make_tensor(wn, W64.astype(np.float32)))
    inits.append(make_tensor(bn, b64.astype(np.float32)))

    t_mm = f"mm_{idx}"
    t_add = out_name if activation == "linear" else f"add_{idx}"
    nodes.append(make_node("MatMul", [inp, wn], [t_mm], f"MatMul_{idx}"))
    nodes.append(make_node("Add", [t_mm, bn], [t_add], f"Add_{idx}"))

    if activation == "linear":
        return t_add
    elif activation == "relu":
        nodes.append(make_node("Relu", [t_add], [out_name], f"Relu_{idx}"))
    elif activation == "tanh":
        nodes.append(make_node("Tanh", [t_add], [out_name], f"Tanh_{idx}"))
    elif activation == "sigmoid":
        nodes.append(make_node("Sigmoid", [t_add], [out_name], f"Sigmoid_{idx}"))
    elif activation == "softmax":
        nodes.append(make_node("Softmax", [t_add], [out_name], f"Softmax_{idx}", [attr_int("axis", -1)]))
    else:
        raise ValueError(f"Unsupported Dense activation: {activation}")
    return out_name


def convert_keras_model(keras_path: str, onnx_path: str, model_name: str) -> float:
    model = load_model(keras_path, compile=False)

    has_lstm = any(l.__class__.__name__ == "LSTM" for l in model.layers)
    input_layers = [l for l in model.layers if l.__class__.__name__ == "InputLayer"]
    is_dual_input = len(input_layers) == 2

    nodes: list[bytes] = []
    inits: list[bytes] = []
    if has_lstm:
        inits.append(make_tensor("sq_axis_1", np.array([1], dtype=np.int64)))

    # Determine input specs
    vi_inputs: list[bytes] = []
    if is_dual_input:
        x_dim = int(input_layers[0].batch_shape[-1])
        b_dim = int(input_layers[1].batch_shape[-1])
        vi_inputs.append(make_value_info("X_input", ["B", x_dim]))
        vi_inputs.append(make_value_info("B_input", ["B", b_dim]))
        nodes.append(make_node("Concat", ["X_input", "B_input"], ["concat_0"], "Concat_0", [attr_int("axis", -1)]))
        cur = "concat_0"
    else:
        bshape = list(input_layers[0].batch_shape)
        if len(bshape) == 3:
            vi_inputs.append(make_value_info("input", ["B", "T", int(bshape[-1])]))
            if has_lstm:
                nodes.append(make_node("Transpose", ["input"], ["x_t0"], "Transpose_in", [attr_ints("perm", [1, 0, 2])]))
                cur = "x_t0"
            else:
                cur = "input"
        elif len(bshape) == 2:
            vi_inputs.append(make_value_info("input", ["B", int(bshape[-1])]))
            cur = "input"
        else:
            raise ValueError(f"Unexpected input shape: {bshape}")

    # Walk layers (handles single-output sequential & BidInfo 2-head branching at the end)
    # Identify output layers by model.output_names / last TimeDistributed heads
    active_layers = [
        l for l in model.layers
        if l.__class__.__name__ not in ("InputLayer", "Dropout", "Cast", "Concatenate")
    ]

    # Detect multi-output heads (e.g. BidInfo has 2 TimeDistributed Dense heads fed by same BN)
    output_layer_names = set()
    for out_t in (model.outputs if isinstance(model.outputs, (list, tuple)) else [model.outputs]):
        kh = getattr(out_t, "_keras_history", None)
        if kh is not None:
            output_layer_names.add(kh.operation.name)

    trunk_layers = [l for l in active_layers if l.name not in output_layer_names]
    head_layers = [l for l in active_layers if l.name in output_layer_names]

    pending_bn: tuple[np.ndarray, np.ndarray] | None = None
    idx = 0

    for layer in trunk_layers:
        cname = layer.__class__.__name__
        if cname == "LSTM":
            K, U, b = [w.astype(np.float64) for w in layer.get_weights()]
            H = int(layer.units)
            if pending_bn is not None:
                s64, o64 = pending_bn
                b = b + o64 @ K
                K = s64[:, None] * K
                pending_bn = None
            W = _reorder_lstm_gates(K, 1).T[None, :, :].astype(np.float32)
            R = _reorder_lstm_gates(U, 1).T[None, :, :].astype(np.float32)
            B = np.concatenate([_reorder_lstm_gates(b, 0), np.zeros(4 * H, dtype=np.float64)])[None, :].astype(np.float32)
            wn, rn, bn = f"lstm_W_{idx}", f"lstm_R_{idx}", f"lstm_B_{idx}"
            inits += [make_tensor(wn, W), make_tensor(rn, R), make_tensor(bn, B)]
            y_raw, y_sq = f"lstm_y_{idx}", f"lstm_sq_{idx}"
            nodes.append(make_node("LSTM", [cur, wn, rn, bn], [y_raw], f"LSTM_{idx}", [attr_int("hidden_size", H)]))
            nodes.append(make_node("Squeeze", [y_raw, "sq_axis_1"], [y_sq], f"Squeeze_{idx}"))
            cur = y_sq
            idx += 1
        elif cname == "BatchNormalization":
            gamma, beta, mean, var = [w.astype(np.float64) for w in layer.get_weights()]
            scale = gamma / np.sqrt(var + float(layer.epsilon))
            offset = beta - mean * scale
            if pending_bn is not None:
                ps, po = pending_bn
                offset = po * scale + offset
                scale = ps * scale
            pending_bn = (scale, offset)
        elif cname in ("Dense", "TimeDistributed"):
            dense = layer.layer if cname == "TimeDistributed" else layer
            W, b = dense.get_weights()
            out_t = f"dense_out_{idx}"
            cur = _emit_dense(nodes, inits, cur, out_t, W, b, dense.activation.__name__, idx, pending_bn)
            pending_bn = None
            idx += 1
        else:
            raise ValueError(f"Unsupported trunk layer {cname} in {model_name}")

    # Emit output head(s)
    vi_outputs: list[bytes] = []
    # Preserve model.outputs order
    ordered_heads = []
    out_tensors = model.outputs if isinstance(model.outputs, (list, tuple)) else [model.outputs]
    head_by_name = {l.name: l for l in head_layers}
    for ot in out_tensors:
        ordered_heads.append(head_by_name[ot._keras_history.operation.name])

    for hi, layer in enumerate(ordered_heads):
        cname = layer.__class__.__name__
        dense = layer.layer if cname == "TimeDistributed" else layer
        W, b = dense.get_weights()
        out_units = int(dense.units)
        raw_out = f"head_raw_{hi}" if has_lstm else f"output_{hi}"
        _emit_dense(nodes, inits, cur, raw_out, W, b, dense.activation.__name__, idx, pending_bn)
        idx += 1
        final_out = f"output_{hi}"
        if has_lstm:
            nodes.append(make_node("Transpose", [raw_out], [final_out], f"Transpose_out_{hi}", [attr_ints("perm", [1, 0, 2])]))
            vi_outputs.append(make_value_info(final_out, ["B", "T", out_units]))
        else:
            if len(input_layers[0].batch_shape) == 3:
                vi_outputs.append(make_value_info(final_out, ["B", "T", out_units]))
            else:
                vi_outputs.append(make_value_info(final_out, ["B", out_units]))

    onnx_bytes = make_model(nodes, inits, vi_inputs, vi_outputs, graph_name=model_name, opset=14)
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    with open(onnx_path, "wb") as f:
        f.write(onnx_bytes)

    # Verify numerical equivalence against Keras 3.15
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(12345)
    if is_dual_input:
        x_dim = int(input_layers[0].batch_shape[-1])
        b_dim = int(input_layers[1].batch_shape[-1])
        x_f16 = rng.standard_normal((16, x_dim)).astype(np.float16)
        b_f16 = rng.standard_normal((16, b_dim)).astype(np.float16)
        tf_out = model([tf.constant(x_f16), tf.constant(b_f16)], training=False).numpy()
        ort_out = sess.run(None, {"X_input": x_f16.astype(np.float32), "B_input": b_f16.astype(np.float32)})[0]
        max_diff = float(np.max(np.abs(tf_out - ort_out)))
    else:
        bshape = list(input_layers[0].batch_shape)
        in_dtype = np.float16 if str(input_layers[0].dtype) == "float16" else np.float32
        test_shape = (16, 7, int(bshape[-1])) if len(bshape) == 3 else (16, int(bshape[-1]))
        x_in = rng.standard_normal(test_shape).astype(in_dtype)
        tf_res = model(tf.constant(x_in), training=False)
        ort_res = sess.run(None, {"input": x_in.astype(np.float32)})
        if isinstance(tf_res, (list, tuple)):
            max_diff = max(float(np.max(np.abs(t.numpy() - o))) for t, o in zip(tf_res, ort_res))
        else:
            max_diff = float(np.max(np.abs(tf_res.numpy() - ort_res[0])))

    print(
        f"  [OK] {model_name:18s}: {os.path.getsize(keras_path)/1e6:5.2f} MB -> "
        f"{os.path.getsize(onnx_path)/1e6:5.2f} MB  max_diff={max_diff:.7f}"
    )
    assert max_diff < 5e-4, f"{model_name} diff too large: {max_diff}"
    return max_diff


def main() -> None:
    tf2_dir = os.path.join(REPO_ROOT, "models", "TF2models")
    onnx_dir = os.path.join(REPO_ROOT, "models", "onnx_v2")

    specs = [
        ("contract",      "Contract_2024-12-09-E50.keras",           "contract.onnx"),
        ("trick",         "Tricks_2024-12-09-E50.keras",             "trick.onnx"),
        ("bidder",        "GIB-BBO-8742_2026-10-23-E30.keras",       "bidder.onnx"),
        ("bidinfo",       "GIB-BBO-8742-Info_2026-10-23-E30.keras",  "bidinfo.onnx"),
        ("lead_suit",     "LeadV3-Suit-Both_2026-10-16.keras",       "lead_suit.onnx"),
        ("lead_nt",       "LeadV3-NT-Both_2026-10-16.keras",         "lead_nt.onnx"),
        ("single_dummy",  "SD_2024-07-08-E20.keras",                 "single_dummy.onnx"),
        ("double_dummy",  "RPDD_2024-07-08-E02.keras",               "double_dummy.onnx"),
        ("lefty_nt",      "lefty_nt_hybrid_2026-10-16.keras",        "lefty_nt.onnx"),
        ("dummy_nt",      "dummy_nt_hybrid_2026-10-16.keras",        "dummy_nt.onnx"),
        ("righty_nt",     "righty_nt_hybrid_2026-10-16.keras",       "righty_nt.onnx"),
        ("decl_nt",       "decl_nt_hybrid_2026-10-16.keras",         "decl_nt.onnx"),
        ("lefty_suit",    "lefty_suit_hybrid_2026-10-16.keras",      "lefty_suit.onnx"),
        ("dummy_suit",    "dummy_suit_hybrid_2026-10-16.keras",      "dummy_suit.onnx"),
        ("righty_suit",   "righty_suit_hybrid_2026-10-16.keras",     "righty_suit.onnx"),
        ("decl_suit",     "decl_suit_hybrid_2026-10-16.keras",       "decl_suit.onnx"),
    ]

    t0 = time.perf_counter()
    print(f"Converting {len(specs)} production models (892ffb7f) to native ONNX -> {onnx_dir}")
    for name, kfile, ofile in specs:
        convert_keras_model(os.path.join(tf2_dir, kfile), os.path.join(onnx_dir, ofile), name)
    print(f"All {len(specs)} models converted & verified in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
