"""Tests for ONNX v2 zero-TF runtime, bridge-solver batching, gevent threadpool
OS locks, per-request isolation, gunicorn CPU-pinning slots, and upstream fixes.
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_gunicorn_conf():
    spec = importlib.util.spec_from_file_location("ben_gunicorn_conf", SRC_DIR / "gunicorn.conf.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. os_lock under gevent.monkey.patch_all() + OS threadpool contention
# ---------------------------------------------------------------------------


def test_os_lock_threadpool_no_deadlock_under_gevent_monkey_patch():
    """Verify new_os_lock() stays a real OS mutex under gevent monkey-patching."""
    script = f"""
import sys
sys.path.insert(0, {str(SRC_DIR)!r})
from gevent import monkey
monkey.patch_all()
import gevent
from os_lock import new_os_lock

lock = new_os_lock()
assert type(lock).__module__ != "gevent._semaphore", f"got gevent lock: {{type(lock)}}"

counter = [0]
def worker():
    for _ in range(2000):
        with lock:
            counter[0] += 1

pool = gevent.get_hub().threadpool
jobs = [pool.spawn(worker) for _ in range(4)]
gevent.joinall(jobs, timeout=10, raise_error=True)
assert counter[0] == 8000, f"expected 8000, got {{counter[0]}}"
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. ONNX v2 runtime: zero TensorFlow import, session dedup, chunking parity
# ---------------------------------------------------------------------------


def test_onnx_v2_loads_without_importing_tensorflow():
    """Loading bridgearena_api_onnx_v2.conf must never import tensorflow or keras."""
    conf_path = SRC_DIR / "config" / "bridgearena_api_onnx_v2.conf"
    script = f"""
import os, sys
os.chdir({str(SRC_DIR)!r})
sys.path.insert(0, {str(SRC_DIR)!r})
import conf as ben_conf
from nn.models_tf2 import Models

cfg = ben_conf.load({str(conf_path)!r})
models = Models.from_conf(cfg, {str(REPO_ROOT)!r}, verbose=False)

assert "tensorflow" not in sys.modules, "tensorflow was imported in ONNX v2 mode"
assert "keras" not in sys.modules, "keras was imported in ONNX v2 mode"
assert models.opponent_model is models.bidder_model, "opponent should share bidder session"
assert models.play_reward_threshold_NN_factor_IMP == 0.5
assert models.low_quality_nn_factor == 0.0
assert models.drop_contradicting_late_layouts is True
assert models.lose_trick_early_from_trick == 9
assert models.suitc_fix_dummy_swap is False
assert models.use_bba is False
assert models.eval_opening_bid is False
assert models.check_final_contract is False
assert models.no_search_threshold == 0.85
assert models.cardbot is not None
assert models.cardbot_use_declaring is True
assert models.cardbot_use_defending is True
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_onnx_config_session_dedup_and_chunking_parity(monkeypatch):
    from nn import onnx_config

    model_path = REPO_ROOT / "models" / "onnx_v2" / "lead_suit.onnx"
    assert model_path.is_file()

    s1 = onnx_config.create_session(str(model_path))
    s2 = onnx_config.create_session(str(model_path))
    assert s1 is s2

    rng = np.random.default_rng(42)
    feed = {}
    for inp in s1.get_inputs():
        shape = [10 if (d is None or isinstance(d, str)) else int(d) for d in inp.shape]
        feed[inp.name] = rng.random(shape, dtype=np.float32)

    monkeypatch.setenv("BEN_ORT_CHUNK_SIZE", "0")
    out_full = onnx_config.run_session(s1, feed)

    monkeypatch.setenv("BEN_ORT_CHUNK_SIZE", "4")
    out_chunked = onnx_config.run_session(s1, feed)

    assert len(out_full) == len(out_chunked)
    for a, b in zip(out_full, out_chunked):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. bridge-solver: real solve, batched leads parity, and OS-thread safety
# ---------------------------------------------------------------------------


def test_bsolver_batched_leads_parity_and_thread_safety():
    from ddsolver import bsolver

    lib_path = bsolver.find_library()
    assert lib_path is not None and os.path.isfile(lib_path), "bsolver native library missing"

    solver = bsolver.BridgeSolver(lib_path, threads=1)
    # Valid 52-card deal in PBN format (N:E:S:W)
    deal = "N:AKQJ.AKQJ.AKQ.AK T987.T987.JT9.QJ 6543.6543.876.T9 2.2.5432.8765432"
    # South declares 3NT (trump=4), West leads (first=3) -> North plays next after lead (first=0)
    # Actually West holds S2 (suit=0, rank=2) and H2 (suit=1, rank=2).
    leads = [(0, 2), (1, 2)]

    # Single-lead reference calls
    ref = []
    for suit, rank in leads:
        res = solver.solve_boards(
            [deal], trump=4, first=3, trick_suit=[suit, 0, 0], trick_rank=[rank, 0, 0], solutions=1, mode=0
        )
        assert len(res) == 1
        ref.append(res[0]["score"][0])

    # Single batched call covering both leads at once
    batched = solver.solve_boards(
        [deal, deal], trump=4, first=3, trick_suit=[0, 0, 0], trick_rank=[0, 0, 0], solutions=1, mode=0, leads=leads
    )
    assert [r["score"][0] for r in batched] == ref

    # Multi-thread safety check (4 concurrent OS threads sharing one BridgeSolver)
    def run_solve():
        out = solver.solve_boards(
            [deal, deal], trump=4, first=3, trick_suit=[0, 0, 0], trick_rank=[0, 0, 0], solutions=1, mode=0, leads=leads
        )
        return [r["score"][0] for r in out]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_solve) for _ in range(12)]
        for fut in futs:
            assert fut.result() == ref


# ---------------------------------------------------------------------------
# 4. Sample.for_request() isolation
# ---------------------------------------------------------------------------


def test_sample_for_request_isolates_settings_and_shares_caches():
    import conf as ben_conf
    from sample import Sample

    cfg = ben_conf.load(str(SRC_DIR / "config" / "bridgearena_api_onnx_v2.conf"))
    base = Sample.from_conf(cfg, verbose=False)
    orig_boards = base.sample_boards_for_auction

    r1 = base.for_request()
    r2 = base.for_request()

    assert r1 is not base
    assert r1 is not r2
    # Settings are isolated per request
    r1.sample_boards_for_auction = 12345
    r1.no_samples_when_no_search = False
    assert base.sample_boards_for_auction == orig_boards
    assert r2.sample_boards_for_auction == orig_boards
    # Bounded LRU caches and OS lock stay shared across requests
    assert r1._cache_lock is base._cache_lock
    assert r1._bid_scores_cache is base._bid_scores_cache
    assert r1._binfo_batch_cache is base._binfo_batch_cache
    assert r1._lead_scores_cache is base._lead_scores_cache


# ---------------------------------------------------------------------------
# 5. Gunicorn per-CPU flock pinning + crash reclaim + CFS unpinned mode
# ---------------------------------------------------------------------------


def test_gunicorn_cpu_pin_flock_reclaim_and_oversubscribe(monkeypatch):
    gconf = _load_gunicorn_conf()

    class DummyLog:
        def info(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def exception(self, *args, **kwargs):
            pass

    def make_worker(pid, n_workers):
        return SimpleNamespace(pid=pid, cfg=SimpleNamespace(workers=n_workers), log=DummyLog())

    pinned_calls = []

    def fake_setaffinity(pid, cpus):
        pinned_calls.append(set(cpus))

    # Avoid importing full gameapi inside post_worker_init
    monkeypatch.setenv("BEN_DISABLE_WARMUP", "1")
    monkeypatch.setenv("BEN_CPU_PIN", "1")
    monkeypatch.setitem(sys.modules, "gameapi", SimpleNamespace())

    gconf.on_starting(SimpleNamespace())

    # Case A: 2 workers on 2 CPUs -> 1:1 pinning, plus reclaim on crash
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", fake_setaffinity, raising=False)

    w1 = make_worker(1001, 2)
    w2 = make_worker(1002, 2)
    try:
        gconf.post_worker_init(w1)
        gconf.post_worker_init(w2)
        assert pinned_calls == [{0}, {1}]

        # Simulate w1 crashing -> kernel closes its flock fd
        os.close(w1._cpu_pin_fd)
        del w1._cpu_pin_fd

        w3 = make_worker(1003, 2)
        gconf.post_worker_init(w3)
        assert pinned_calls[-1] == {0}, "respawned worker should reclaim vacated CPU 0"
        os.close(w3._cpu_pin_fd)
    finally:
        for w in (w1, w2):
            fd = getattr(w, "_cpu_pin_fd", None)
            if fd is not None:
                os.close(fd)
        gconf.on_starting(SimpleNamespace())

    # Case B: 4 workers on 2 CPUs (workers > cores) -> skip 1:1 pinning for CFS
    pinned_calls.clear()
    w_over = make_worker(2001, 4)
    gconf.post_worker_init(w_over)
    assert pinned_calls == []
    assert not hasattr(w_over, "_cpu_pin_fd")

    # Case C: BEN_CPU_PIN=0 -> skip pinning even when workers <= cores
    monkeypatch.setenv("BEN_CPU_PIN", "0")
    w_nopin = make_worker(2002, 2)
    gconf.post_worker_init(w_nopin)
    assert pinned_calls == []


# ---------------------------------------------------------------------------
# 6. Upstream crash fixes: bidding.get_level on PASS & EPBOT_MAX_CALLS=53
# ---------------------------------------------------------------------------


def test_bidding_get_level_handles_non_contract_calls():
    from bidding import bidding

    for non_contract in ("PASS", "P", "X", "XX", "PAD_START", "PAD_END", ""):
        assert bidding.get_level(non_contract) == 0
    assert bidding.get_level("1C") == 1
    assert bidding.get_level("4H") == 4
    assert bidding.get_level("7N") == 7


def test_bba_close_long_auction_caps_at_53():
    from bba.BBA import BBABotBid

    assert BBABotBid.EPBOT_MAX_CALLS == 53

    # Declarer ran from an earlier double -> defenders double the final run-out
    ran_from_x = ["1C", "X", "1D"]
    assert BBABotBid.close_long_auction(ran_from_x)[-4:] == ["X", "PASS", "PASS", "PASS"]

    # Undoubled auction with no prior double -> closed with 3 passes
    undoubled = ["1C", "1D", "2C", "2D"]
    assert BBABotBid.close_long_auction(undoubled)[-4:] == ["2D", "PASS", "PASS", "PASS"]

    # Redoubled -> strips XX and closes doubled
    redoubled = ["1C", "X", "XX"]
    assert BBABotBid.close_long_auction(redoubled)[-4:] == ["X", "PASS", "PASS", "PASS"]


# ---------------------------------------------------------------------------
# 7. Lean API runtime: gameapi boots without absl/tensorflow installed
# ---------------------------------------------------------------------------


def test_gameapi_source_guards_absl_import():
    """gameapi.py must not require absl-py (TensorFlow transitive) at import time."""
    src = (REPO_ROOT / "src" / "gameapi.py").read_text(encoding="utf-8")
    assert "try:\n    import absl.logging" in src
    assert "except ImportError:" in src


def test_mp_scoring_preserves_sub_percent_precision():
    """MP percentages keep 2 decimal places instead of integer-rounding close plays."""
    import calculate

    # Card A beats Card B on 50.4% of probability mass -> must strictly outrank B
    dd = {1: [10, 9], 2: [9, 10]}
    probs = [0.504, 0.496]
    scores = calculate.calculate_mp_score_probability(dd, probs)
    assert scores[1] > scores[2]
    assert scores[1] == 50.4
    assert scores[2] == 49.6

    # Equal-weight MP score preserves 2 decimals on 3-way splits
    eq_scores = calculate.calculate_mp_score({1: [10, 10, 9], 2: [9, 9, 10]})
    assert eq_scores[1] == 66.67
    assert eq_scores[2] == 33.33


def test_gameapi_bid_offloads_botbid_and_falls_back_on_custom_cc():
    """Simulated BotBid calls run via _run_in_threadpool; custom CCs fall back to BBA using realpath."""
    src = (REPO_ROOT / "src" / "gameapi.py").read_text(encoding="utf-8")
    assert "_run_in_threadpool(hint_bot.bid, auction)" in src
    assert "use_bba_for_req" in src
    assert "os.path.realpath(file_us) != os.path.realpath(req_models.bba_our_cc)" in src

