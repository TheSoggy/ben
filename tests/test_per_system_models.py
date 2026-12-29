"""Tests for per-system ONNX bidding/bidinfo models across all 5 served convention cards."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from bba import cc_registry  # noqa: E402


def test_all_five_systems_have_valid_onnx_models_without_tensorflow(monkeypatch) -> None:
    monkeypatch.setenv("BEN_HOME", str(REPO_ROOT))
    assert set(cc_registry.SYSTEM_MODELS.keys()) == {"gib_bbo", "sayc", "acol", "polish_club", "precision"}

    x = np.zeros((2, 3, 193), dtype=np.float32)
    x[:, :, 0] = 1.0
    x[:, :, 1] = 1.0

    for slug in sorted(cc_registry.CARDS.keys()):
        card_path = cc_registry.path_for(slug)
        assert cc_registry.slug_for_path(card_path) == slug

        pair = cc_registry.get_system_models(slug)
        assert pair is not None, f"missing ONNX models for {slug}"
        bidder, binfo = pair

        probs, _ = bidder.pred_fun_seq(x)
        assert probs.shape == (2, 3, 40)
        np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-4)

        hcp, shp = binfo.pred_fun(x)
        assert hcp.shape == (2, 3, 3)
        assert shp.shape == (2, 3, 12)

    assert "tensorflow" not in sys.modules


def test_apply_convention_cards_isolates_per_request_and_supports_asymmetric_tables(monkeypatch) -> None:
    monkeypatch.setenv("BEN_HOME", str(REPO_ROOT))
    gib_bidder, gib_binfo = cc_registry.get_system_models("gib_bbo")
    base = SimpleNamespace(
        use_bba=False,
        bba_our_cc=cc_registry.path_for("gib_bbo"),
        bba_their_cc=cc_registry.path_for("gib_bbo"),
        bidder_model=gib_bidder,
        opponent_model=gib_bidder,
        binfo_model=gib_binfo,
    )

    # Asymmetric table: NS plays Acol, EW plays Precision
    req = copy.copy(base)
    use_bba, file_us, file_them = cc_registry.apply_convention_cards(req, "acol", "precision")
    assert use_bba is False
    assert os.path.realpath(file_us) == os.path.realpath(cc_registry.path_for("acol"))
    assert os.path.realpath(file_them) == os.path.realpath(cc_registry.path_for("precision"))
    assert req.bidder_model is not base.bidder_model
    assert req.opponent_model is not base.opponent_model
    assert req.bidder_model is not req.opponent_model
    assert req.binfo_model is not base.binfo_model
    assert req.opponent_binfo_model is not req.binfo_model
    # Base shared models object untouched
    assert base.bidder_model is gib_bidder
    assert base.opponent_model is gib_bidder
    assert base.binfo_model is gib_binfo

    # Default gib_bbo reuses base models with zero extra sessions
    req_gib = copy.copy(base)
    use_bba_g, _, _ = cc_registry.apply_convention_cards(req_gib, "gib_bbo", "gib_bbo")
    assert use_bba_g is False
    assert req_gib.bidder_model is gib_bidder
    assert req_gib.opponent_model is gib_bidder
    assert req_gib.binfo_model is gib_binfo
