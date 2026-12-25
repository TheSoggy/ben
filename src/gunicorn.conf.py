"""Gunicorn configuration for Ben AI bridge engine.

Uses gevent workers (compatible with existing monkey patching in gameapi.py).
Preloads app so TensorFlow models are loaded once in the master process and
shared across workers via copy-on-write memory.

Override workers at runtime:  BEN_WORKERS=8 gunicorn -c gunicorn.conf.py gameapi:app
"""

import os

# --- Server socket ---
bind = f"0.0.0.0:{os.environ.get('BEN_PORT', '8085')}"

# --- Worker processes ---
workers = int(os.environ.get("BEN_WORKERS", "4"))
worker_class = "gevent"
worker_connections = 100

# --- Timeouts ---
timeout = 120  # matches previous gevent WSGIServer connection_timeout
graceful_timeout = 30
# Keep idle HTTP connections alive for 30 s. Default is 2 s, which means
# any connection sitting between bot turns longer than that gets closed
# server-side — Phoenix's Finch pool then hands out the dead socket on
# the next checkout, and the request fails with `:closed`. We saw this
# fire ~3 times per 30 min of load testing.
#
# Pair this with Phoenix's Finch `conn_max_idle_time` < 30 s so the
# CLIENT closes idle connections before the SERVER does — that way the
# checkout-vs-close race never happens.
keepalive = 30

# --- Preload ---
# Enabled with fork-safe deferred runtime initialization: the master process
# imports gameapi (TensorFlow, Keras, NumPy, Flask, gevent, and convention-card
# verification) while strictly single-threaded, sharing ~235-400 MiB of Python
# and libtensorflow pages across workers via copy-on-write. TensorFlow model
# loading (which spawns Eigen C++ threads), native EPBot/BBA (NativeAOT .NET
# threads), CoreCLR (if enabled), and DDS are deferred to `post_worker_init`
# so every worker initializes them cleanly post-fork with zero deadlock/crash.
os.environ.setdefault("BEN_DEFER_WORKER_INIT", "1")
preload_app = True

# --- Logging ---
accesslog = "-"
errorlog = "-"
loglevel = "info"

# --- Process naming ---
proc_name = "ben-bridge-ai"


# --- Hooks ---
def on_starting(server):
    """Clear stale per-CPU lock files from any prior container/process run."""
    import glob as _glob

    for path in _glob.glob("/tmp/ben_cpu_slot_*.lock"):
        try:
            os.unlink(path)
        except OSError:
            pass


def when_ready(server):
    """Freeze preloaded Python objects before forking workers.

    Without `gc.freeze()`, the first `gc.collect()` in each child worker
    writes `gc_refs` headers across every preloaded TensorFlow/Keras/NumPy
    Python object, breaking ~167 MiB of copy-on-write sharing per worker.
    Freezing moves those long-lived module objects out of cyclic GC tracking
    so forked workers keep CoW pages shared and run faster GC cycles.
    """
    import gc as _gc

    _gc.collect()
    _gc.freeze()
    server.log.info(
        "ben master: froze %d preloaded Python objects for CoW sharing",
        _gc.get_freeze_count(),
    )


def post_worker_init(worker):
    """Warm up every TF predictor immediately after the worker forks.

    Concurrent first-calls to ``@tf.function`` race on the trace cache and
    corrupted state in the reverted ``BoundedSemaphore(2)`` experiment. The
    fix is to populate every trace once per worker process before any real
    request arrives. After this call, ``model_lock_play`` can in principle
    be relaxed because no further tracing happens on the hot path.

    Failures here downgrade to warnings rather than aborting boot — a
    partial warmup is still better than a worker that refuses to start.
    Set ``BEN_DISABLE_WARMUP=1`` to bypass entirely (debug only).
    """
    import os as _os

    # Pin this worker to a single dedicated CPU ONLY when workers <= available
    # CPUs. When workers <= cores, 1:1 pinning avoids L1/L2 cache cold-eviction
    # on vCPU migration (~5-15% win). When workers > cores (oversubscribed for
    # concurrency/HoL absorption, e.g., 4 workers on cpuset 0-1 or 6-8 workers
    # on 4 cores), modulo pinning stacks workers unevenly onto a subset of cores
    # and prevents CFS from using an idle sibling core — so leave the full
    # container cpuset intact and let Linux CFS load-balance across all cores.
    #
    # When pinning 1:1, claim a slot via non-blocking per-CPU flock rather than
    # an incrementing counter file: if a worker crashes or is OOM-killed, the
    # kernel automatically releases its flock so the respawned worker reclaims
    # the exact vacated core instead of colliding with a live worker.
    if _os.environ.get("BEN_CPU_PIN", "1").strip().lower() not in ("0", "false", "no"):
        try:
            import fcntl

            cpu_list = sorted(_os.sched_getaffinity(0))
            n_workers = getattr(getattr(worker, "cfg", None), "workers", workers)
            if cpu_list and n_workers <= len(cpu_list):
                pinned_cpu = None
                for cpu in cpu_list:
                    slot_path = f"/tmp/ben_cpu_slot_{cpu}.lock"
                    fd = _os.open(slot_path, _os.O_CREAT | _os.O_RDWR, 0o600)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        # Hold fd open on the worker for its entire lifetime so
                        # the kernel releases the slot automatically on exit.
                        worker._cpu_pin_fd = fd
                        pinned_cpu = cpu
                        break
                    except BlockingIOError:
                        _os.close(fd)
                if pinned_cpu is not None:
                    _os.sched_setaffinity(0, {pinned_cpu})
                    worker.log.info(
                        "ben: pinned worker pid=%s to cpu=%d (workers=%d, available=%s)",
                        worker.pid, pinned_cpu, n_workers, cpu_list,
                    )
                else:
                    worker.log.info(
                        "ben: all %d CPU slots claimed; leaving worker pid=%s across cpuset=%s",
                        len(cpu_list), worker.pid, cpu_list,
                    )
            elif cpu_list:
                worker.log.info(
                    "ben: skipping 1:1 CPU pinning (workers=%d > available_cpus=%d %s); "
                    "allowing CFS scheduling across full cpuset",
                    n_workers, len(cpu_list), cpu_list,
                )
        except (AttributeError, OSError, ImportError) as exc:
            # macOS / non-Linux dev environments don't have sched_setaffinity;
            # `fcntl.flock` may also be missing on Windows. Either way, just
            # skip pinning and let the kernel scheduler do its thing.
            worker.log.info("ben: skipping CPU pinning (%s)", exc)

    try:
        import gameapi as _gameapi
    except Exception as exc:  # noqa: BLE001
        worker.log.exception("ben warmup: gameapi import failed (%s)", exc)
        return

    # Complete post-fork runtime initialization (TF models, DDS, lazy BBA).
    # Runs after CPU pinning so DDS honours the worker's pinned affinity.
    if hasattr(_gameapi, "init_worker_runtime"):
        worker.log.info("ben worker init: loading models and solver post-fork")
        _gameapi.init_worker_runtime()
        worker.log.info("ben worker init: complete")

    if _os.environ.get("BEN_DISABLE_WARMUP") == "1":
        worker.log.info("ben warmup: disabled via BEN_DISABLE_WARMUP")
        return

    models = getattr(_gameapi, "models", None)
    if models is None or not hasattr(models, "warm_up"):
        worker.log.warning("ben warmup: gameapi.models has no warm_up()")
        return

    worker.log.info("ben warmup: starting TF tracing warmup")
    try:
        models.warm_up()
        worker.log.info("ben warmup: complete")
    except Exception as exc:  # noqa: BLE001
        worker.log.exception("ben warmup: failed mid-flight (%s)", exc)

    # Freeze long-lived post-fork model & trace objects too so per-request
    # `gc.collect()` only scans request-scoped allocations (<1 ms vs ~63 ms).
    import gc as _gc
    _gc.collect()
    _gc.freeze()


def worker_exit(server, worker):
    """Bypass macOS post-fork C++ static destructors on worker exit.

    On macOS (`darwin`), onnxruntime's `OneDsTelemetry::~OneDsTelemetry()`
    can call `sqlite3_exec() -> _os_log_preferences_refresh()` during C++ static
    teardown after `fork()`, triggering a SIGSEGV CrashReporter dialog. Paired
    with `ort.disable_telemetry_events()` in `nn/onnx_config.py`, calling
    `os._exit(0)` here on darwin guarantees clean rc=0 worker teardown while
    leaving Linux production shutdown unchanged.
    """
    import sys as _sys

    if _sys.platform == "darwin":
        try:
            _sys.stdout.flush()
            _sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)
