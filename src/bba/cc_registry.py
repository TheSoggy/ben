"""The convention cards this server will serve, and the only way a request names one.

`BBA/CC/` holds twenty `.bbsa` files, most of them *opponent profiles* — models of
other robots (Shark, WBridge5, Q-Plus, Blue Chip, Meadowlark, LIA, Micro Bridge)
rather than systems a person would say they play. This registry is the curated
subset: one file per BBA system type, so every entry is a real bidding system and
the five together cover the whole of `set_system_type`'s vocabulary
(0 = 2/1, 1 = SAYC, 2 = Polish Club, 3 = Precision, 4 = Acol).

**The keys are the API, and the filenames are not.** A caller sends
``file_us=acol``; it never sends a filename, an extension or a path. `resolve/2`
is an exact dictionary lookup followed by a join this module performs itself —
there is no `os.listdir`, no glob, and at no point is the caller's string joined
onto a path. That is deliberate and load-bearing: `/bids` used to do
``os.path.join(base_path, "BBA/CC/" + request.args.get("file_us"))``, which walks
out of the directory on `../` for the asking.

`verify_all()` is called at boot so a card missing from the image is a startup
failure with a filename in it, rather than a 500 the first time somebody plays
that system.
"""

import os
from os_lock import new_os_lock

# key -> filename under BBA/CC/. One per BBA system type; see the module docstring
# for why the rest of the directory is not here. Keys cross the wire, so they are
# lowercase and underscored and must stay stable — the Elixir side stores them on
# `games` rows, and a renamed key orphans every table that used it.
CARDS = {
    # System type 0 — 2/1 game force. The site default, and what every robot
    # bid before convention cards existed.
    "gib_bbo": "GIB-BBO.bbsa",
    # System type 1 — Standard American Yellow Card. Note this is *not*
    # `default.bbsa`, which is also type 1 but is upstream's example file.
    "sayc": "BEN-SAYC.bbsa",
    # System type 4 — Acol.
    "acol": "Acol.bbsa",
    # System type 2 — Wspólny Język / Polish Club.
    "polish_club": "WJ.bbsa",
    # System type 3 — Precision, in its Meckwell flavour.
    "precision": "Meckwell.bbsa",
}

# Per-system native ONNX (bidder, bidinfo) paths relative to base_path().
# Enables botbid24 simulation and system-matched cardplay/lead sampling for every
# served convention card, lazily loaded per worker on first request.
SYSTEM_MODELS = {
    "gib_bbo": ("models/onnx_v2/bidder.onnx", "models/onnx_v2/bidinfo.onnx"),
    "sayc": ("models/onnx_v2/sayc_bidder.onnx", "models/onnx_v2/sayc_bidinfo.onnx"),
    "acol": ("models/onnx_v2/acol_bidder.onnx", "models/onnx_v2/acol_bidinfo.onnx"),
    "polish_club": ("models/onnx_v2/polish_club_bidder.onnx", "models/onnx_v2/polish_club_bidinfo.onnx"),
    "precision": ("models/onnx_v2/precision_bidder.onnx", "models/onnx_v2/precision_bidinfo.onnx"),
}

_SYSTEM_MODEL_CACHE = {}
_SYSTEM_MODEL_LOCK = new_os_lock()


def base_path():
    """Where `BBA/` lives. Same rule the rest of the server uses."""
    return os.getenv("BEN_HOME") or ".."


def keys():
    """The served keys, sorted, for `/systems` and for tests."""
    return sorted(CARDS)


def path_for(key):
    """The absolute path of a served card, or None if `key` is not one.

    Separate from `resolve/2` so `verify_all()` can ask about a key without
    having a fallback to hand.
    """
    filename = CARDS.get(key)

    if filename is None:
        return None

    return os.path.join(base_path(), "BBA", "CC", filename)


def resolve(key, fallback):
    """Turn a request's card key into a path, or fall back.

    `fallback` is the configured default (`models.bba_our_cc` /
    `models.bba_their_cc`), already a path. An absent, blank or unknown key
    resolves to it — an unknown key is somebody's stale bookmark or a
    probe, and neither deserves an error page that names the filesystem.

    A caller who needs to know whether their key was recognised should ask
    `/systems` first; that is what it is for.
    """
    if not key:
        return fallback

    return path_for(key) or fallback


def slug_for_path(path):
    """Reverse-resolve a `.bbsa` file path (handling symlinks like Docker `/BBA`) to its slug."""
    if not path:
        return None
    target = os.path.realpath(path)
    for key in CARDS:
        card_path = path_for(key)
        if card_path and os.path.realpath(card_path) == target:
            return key
    return None


def get_system_models(slug, default_models=None):
    """Return `(bidder_model, binfo_model)` ONNX wrappers for `slug`, or `None` if unavailable.

    `gib_bbo` reuses `default_models` directly with zero extra memory; other
    served systems load lazily on first request via `nn.onnx_config.create_session`
    and are cached per worker behind an OS lock.
    """
    if not slug or slug not in SYSTEM_MODELS:
        return None
    if slug == "gib_bbo" and default_models is not None:
        bidder_rel, binfo_rel = SYSTEM_MODELS["gib_bbo"]
        exp_bidder = os.path.realpath(os.path.join(base_path(), bidder_rel))
        exp_binfo = os.path.realpath(os.path.join(base_path(), binfo_rel))
        cur_bidder = getattr(default_models.bidder_model, "model_path", None)
        cur_binfo = getattr(default_models.binfo_model, "model_path", None)
        if (
            cur_bidder and cur_binfo
            and os.path.realpath(cur_bidder) == exp_bidder
            and os.path.realpath(cur_binfo) == exp_binfo
        ):
            return default_models.bidder_model, default_models.binfo_model

    with _SYSTEM_MODEL_LOCK:
        cached = _SYSTEM_MODEL_CACHE.get(slug)
        if cached is not None:
            return cached

        bidder_rel, binfo_rel = SYSTEM_MODELS[slug]
        bidder_path = os.path.join(base_path(), bidder_rel)
        binfo_path = os.path.join(base_path(), binfo_rel)
        if not (os.path.isfile(bidder_path) and os.path.isfile(binfo_path)):
            return None

        from nn.bidder_onnx import Bidder
        from nn.bid_info_onnx import BidInfo

        pair = (
            Bidder(f"{slug}_bidder", bidder_path, alert_supported=False),
            BidInfo(binfo_path),
        )
        _SYSTEM_MODEL_CACHE[slug] = pair
        return pair


def apply_convention_cards(req_models, file_us_arg, file_them_arg):
    """Bind per-request convention cards and matching ONNX bidder/bidinfo onto `req_models`.

    Returns `(use_bba_for_req, file_us, file_them)`. Mutates only the per-request
    shallow copy `req_models`, never the worker's shared base `models`.
    """
    default_our = req_models.bba_our_cc
    default_their = req_models.bba_their_cc
    file_us = resolve(file_us_arg, default_our)
    file_them = resolve(file_them_arg, default_their)
    req_models.bba_our_cc = file_us
    req_models.bba_their_cc = file_them

    us_slug = slug_for_path(file_us)
    them_slug = slug_for_path(file_them)
    us_pair = get_system_models(us_slug, req_models) if us_slug else None
    them_pair = get_system_models(them_slug, req_models) if them_slug else None

    if us_pair is not None and them_pair is not None:
        req_models.bidder_model = us_pair[0]
        req_models.binfo_model = us_pair[1]
        req_models.opponent_model = them_pair[0]
        req_models.opponent_binfo_model = them_pair[1]
        return bool(req_models.use_bba), file_us, file_them

    # Unknown or un-modelled card: fall back to pure BBA
    return True, file_us, file_them


def verify_all():
    """Assert every served card exists and parses. Raises at boot, not at play.

    Parsing is checked as well as existence because `BBABotBid.load_ccs` reads
    these with ``key, value = line.strip().split(' = ')`` — a file that is
    present but malformed fails exactly as loudly as one that is missing, and
    the point of this check is that neither reaches a request.
    """
    for key in keys():
        path = path_for(key)

        with open(path, "r") as file:
            for i, line in enumerate(file):
                stripped = line.strip()

                if not stripped:
                    continue

                name, _, value = stripped.partition(" = ")

                if not value:
                    raise ValueError(f"convention card {key} ({path}) line {i + 1}: not `key = value`")

                if i == 0 and name == "System type":
                    int(value)
