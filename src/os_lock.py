"""Real OS-thread mutex safe under gevent.monkey.patch_all().

After ``gevent.monkey.patch_all()``, ``threading.Lock()`` returns a cooperative
gevent semaphore (``gevent.thread.LockType``) that deadlocks when contended
across real OS threads (such as ``gevent.get_hub().threadpool`` workers).

Short-held internal locks guarding shared caches, timing stats, or DLL init
that may be entered from both the main gevent hub and threadpool OS threads
MUST use ``new_os_lock()``. Request-level concurrency gates acquired on greenlets
(``model_lock_play``, ``model_lock_bid``) MUST stay cooperative gevent locks.
"""

import threading


def new_os_lock():
    """Return a real OS-level lock even when gevent monkey-patching is active."""
    try:
        from gevent import monkey

        if monkey.is_module_patched("_thread") or monkey.is_module_patched("threading"):
            return monkey.get_original("_thread", "allocate_lock")()
    except Exception:
        pass
    return threading.Lock()
