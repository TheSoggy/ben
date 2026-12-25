"""
Shared ONNX Runtime configuration for all models.

Centralizes session options, memory-arena policy, thread counts, optional
large-batch chunking, and session deduplication. Every knob defaults to the
production-safe low-memory setting and can be overridden via environment
variables for systematic benchmarking:

  BEN_ORT_ARENA=1|0            enable_cpu_mem_arena (default: 1)
  BEN_ORT_MEM_PATTERN=1|0      enable_mem_pattern (default: 1)
  BEN_ORT_SHARED_ARENA=1|0     register shared env BFCArena with kSameAsRequested (default: 1)
  BEN_ORT_ARENA_SHRINK=off|big|all  shrink CPU arena via RunOptions (default: big)
  BEN_ORT_SHRINK_THRESHOLD=N   batch size above which shrink=big triggers (default: 512)
  BEN_ORT_CHUNK_SIZE=N         split batch dim > N into chunks (default: 512; 0 disables)
  BEN_ORT_INTRA_THREADS=N      intra_op_num_threads (default: 1)
  BEN_ORT_INTER_THREADS=N      inter_op_num_threads (default: 1)
  BEN_ORT_EXEC_MODE=seq|par    execution_mode (default: seq)
  BEN_ORT_OPT_LEVEL=basic|extended|all  graph_optimization_level (default: all)
  BEN_ORT_SHARE_SESSIONS=1|0   reuse InferenceSession for identical canonical paths (default: 1)
"""

from __future__ import annotations

import os
import numpy as np
import onnxruntime as ort

# Disable ORT's OneDsTelemetry at import time: on macOS (and post-fork workers),
# OneDsTelemetry::~OneDsTelemetry() -> sqlite3_exec() -> _os_log_preferences_refresh()
# can SIGSEGV during C++ static teardown on worker exit.
try:
    ort.disable_telemetry_events()
except Exception:
    pass

_SHARED_ALLOCATOR_REGISTERED = False
_SESSION_CACHE: dict[str, ort.InferenceSession] = {}
_RO_PLAIN: ort.RunOptions | None = None
_RO_SHRINK: ort.RunOptions | None = None


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return int(val.strip())


def _ensure_shared_allocator() -> None:
    global _SHARED_ALLOCATOR_REGISTERED
    if _SHARED_ALLOCATOR_REGISTERED:
        return
    if not _env_bool("BEN_ORT_SHARED_ARENA", True):
        return
    if not _env_bool("BEN_ORT_ARENA", True):
        return
    # arena_extend_strategy=1 -> kSameAsRequested (prevents exponential doubling)
    arena_cfg = ort.OrtArenaCfg({"arena_extend_strategy": 1})
    mem_info = ort.OrtMemoryInfo(
        "Cpu",
        ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR,
        0,
        ort.OrtMemType.DEFAULT,
    )
    try:
        ort.create_and_register_allocator(mem_info, arena_cfg)
    except Exception:
        # Already registered in this process
        pass
    _SHARED_ALLOCATOR_REGISTERED = True


def _get_run_options(shrink: bool) -> ort.RunOptions:
    global _RO_PLAIN, _RO_SHRINK
    if shrink:
        if _RO_SHRINK is None:
            ro = ort.RunOptions()
            ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
            _RO_SHRINK = ro
        return _RO_SHRINK
    if _RO_PLAIN is None:
        _RO_PLAIN = ort.RunOptions()
    return _RO_PLAIN


def get_session_options() -> ort.SessionOptions:
    """Get configured SessionOptions for ONNX Runtime."""
    _ensure_shared_allocator()
    sess_options = ort.SessionOptions()

    use_arena = _env_bool("BEN_ORT_ARENA", True)
    use_pattern = _env_bool("BEN_ORT_MEM_PATTERN", True)
    use_shared = _env_bool("BEN_ORT_SHARED_ARENA", True) and use_arena

    sess_options.enable_cpu_mem_arena = use_arena
    sess_options.enable_mem_pattern = use_pattern
    if use_shared:
        sess_options.add_session_config_entry("session.use_env_allocators", "1")
    sess_options.add_session_config_entry("session.set_denormal_as_zero", "1")

    sess_options.intra_op_num_threads = _env_int("BEN_ORT_INTRA_THREADS", 1)
    sess_options.inter_op_num_threads = _env_int("BEN_ORT_INTER_THREADS", 1)

    exec_mode = os.getenv("BEN_ORT_EXEC_MODE", "seq").strip().lower()
    if exec_mode in ("par", "parallel"):
        sess_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
    else:
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    opt_level = os.getenv("BEN_ORT_OPT_LEVEL", "all").strip().lower()
    if opt_level == "basic":
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    elif opt_level == "extended":
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    else:
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return sess_options


def create_session(model_path: str, cache_key: str | None = None) -> ort.InferenceSession:
    """Create (or reuse) a CPUExecutionProvider ONNX InferenceSession."""
    share = _env_bool("BEN_ORT_SHARE_SESSIONS", True)
    key = cache_key or os.path.realpath(model_path)
    if share and key in _SESSION_CACHE:
        return _SESSION_CACHE[key]
    sess = ort.InferenceSession(
        model_path,
        get_session_options(),
        providers=["CPUExecutionProvider"],
    )
    if share:
        _SESSION_CACHE[key] = sess
    return sess


def run_session(
    session: ort.InferenceSession,
    feed_dict: dict[str, np.ndarray],
    output_names: list[str] | None = None,
) -> list[np.ndarray]:
    """Run an ONNX session with configured chunking and arena-shrinkage policy."""
    chunk_size = _env_int("BEN_ORT_CHUNK_SIZE", 512)
    shrink_mode = os.getenv("BEN_ORT_ARENA_SHRINK", "big").strip().lower()
    shrink_thresh = _env_int("BEN_ORT_SHRINK_THRESHOLD", 512)

    first_arr = next(iter(feed_dict.values()))
    batch_n = int(first_arr.shape[0])

    if chunk_size > 0 and batch_n > chunk_size:
        ro = _get_run_options(shrink=(shrink_mode == "all"))
        chunks = []
        for start in range(0, batch_n, chunk_size):
            end = start + chunk_size
            sub_feed = {k: v[start:end] for k, v in feed_dict.items()}
            chunks.append(session.run(output_names, sub_feed, run_options=ro))
        if shrink_mode == "big":
            # Nothing extra needed since chunk_size <= shrink_thresh kept arena bounded
            pass
        n_outs = len(chunks[0])
        return [np.concatenate([c[i] for c in chunks], axis=0) for i in range(n_outs)]

    should_shrink = (
        shrink_mode == "all"
        or (shrink_mode == "big" and batch_n > shrink_thresh)
    )
    ro = _get_run_options(shrink=should_shrink)
    return session.run(output_names, feed_dict, run_options=ro)
