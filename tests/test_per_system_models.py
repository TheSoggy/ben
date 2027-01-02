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

    # Re-applying gib_bbo onto an already-mutated req_models never leaks the previous system
    use_bba_re, _, _ = cc_registry.apply_convention_cards(req, "gib_bbo", "gib_bbo")
    assert use_bba_re is False
    assert os.path.realpath(req.bidder_model.model_path) == os.path.realpath(
        os.path.join(str(REPO_ROOT), cc_registry.SYSTEM_MODELS["gib_bbo"][0])
    )
    assert os.path.realpath(req.binfo_model.model_path) == os.path.realpath(
        os.path.join(str(REPO_ROOT), cc_registry.SYSTEM_MODELS["gib_bbo"][1])
    )


class _ConstBinfo:
    def __init__(self, hcp_val: float, shp_val: float) -> None:
        self.hcp_val = hcp_val
        self.shp_val = shp_val

    def pred_fun(self, A):
        n, steps, _ = A.shape
        return (
            np.full((n, steps, 3), self.hcp_val, dtype=np.float32),
            np.full((n, steps, 12), self.shp_val, dtype=np.float32),
        )


def test_predict_binfo_merged_and_cardbot_bidinfo_mixed_cc() -> None:
    import binary
    from cardbot.engine import CardbotEngine, CardbotConfig

    us_binfo = _ConstBinfo(1.0, 10.0)
    opp_binfo = _ConstBinfo(2.0, 20.0)
    alt_opp_binfo = _ConstBinfo(3.0, 30.0)

    models = SimpleNamespace(
        binfo_model=us_binfo,
        opponent_binfo_model=opp_binfo,
        ns=1,
        ew=1,
        model_version=3,
        n_cards_bidding=24,
    )
    A = np.zeros((1, 2, 193), dtype=np.float16)

    # Normal observer perspective: partner (idx 1) = us, LHO/RHO (idx 0, 2) = opp
    hcp, shp = binary._predict_binfo_merged(A, models, swap_sides=False)
    np.testing.assert_array_equal(hcp[0, -1], [2.0, 1.0, 2.0])
    np.testing.assert_array_equal(shp[0, -1, 0:4], [20.0] * 4)
    np.testing.assert_array_equal(shp[0, -1, 4:8], [10.0] * 4)
    np.testing.assert_array_equal(shp[0, -1, 8:12], [20.0] * 4)

    # Swapped perspective (e.g. declarer scoring opponent LHO's opening lead):
    # LHO's partner (idx 1) = opp, LHO's opponents (idx 0, 2) = us
    hcp_s, shp_s = binary._predict_binfo_merged(A, models, swap_sides=True)
    np.testing.assert_array_equal(hcp_s[0, -1], [1.0, 2.0, 1.0])
    np.testing.assert_array_equal(shp_s[0, -1, 0:4], [10.0] * 4)
    np.testing.assert_array_equal(shp_s[0, -1, 4:8], [20.0] * 4)
    np.testing.assert_array_equal(shp_s[0, -1, 8:12], [10.0] * 4)

    # CardbotEngine._get_bidinfo uses merged binfo and separates cache keys by opponent_binfo_model
    eng = CardbotEngine.__new__(CardbotEngine)
    eng.cfg = CardbotConfig()
    from collections import OrderedDict
    from os_lock import new_os_lock
    eng._cache_lock = new_os_lock()
    eng._bidinfo_cache = OrderedDict()
    eng._bidinfo_cache_max = 16

    own_mask = (1 << 13) - 1
    out1 = eng._get_bidinfo(
        auction=["1C", "PASS", "1H", "PASS", "PASS", "PASS"],
        vuln=[False, False],
        seat_nesw=0,
        initial_own_mask=own_mask,
        models=models,
    )
    assert out1 is not None
    np.testing.assert_array_equal(out1[:3], [2.0, 1.0, 2.0])
    np.testing.assert_array_equal(out1[3:7], [20.0] * 4)
    np.testing.assert_array_equal(out1[7:11], [10.0] * 4)
    np.testing.assert_array_equal(out1[11:15], [20.0] * 4)

    # Changing opponent_binfo_model must not hit stale cache entry
    models_alt = copy.copy(models)
    models_alt.opponent_binfo_model = alt_opp_binfo
    out2 = eng._get_bidinfo(
        auction=["1C", "PASS", "1H", "PASS", "PASS", "PASS"],
        vuln=[False, False],
        seat_nesw=0,
        initial_own_mask=own_mask,
        models=models_alt,
    )
    assert out2 is not None
    np.testing.assert_array_equal(out2[:3], [3.0, 1.0, 3.0])


def test_opening_lead_scores_nn_swaps_binfo_for_declarer_and_isolates_cache() -> None:
    import conf
    from sample import Sample

    cfg = conf.load(str(REPO_ROOT / "src" / "config" / "bridgearena_api_onnx_v2.conf"))
    sampler = Sample.from_conf(cfg, verbose=False)

    seen_b: list[np.ndarray] = []

    class _EchoLeadModel:
        def pred_fun(self, x, b):
            seen_b.append(b.copy())
            out = np.full((x.shape[0], 32), 1.0 / 32.0, dtype=np.float32)
            # Encode b[:, 1] (leader's partner HCP) into card 0 score so cache collisions are observable
            out[:, 0] = np.clip(b[:, 1] * 0.1, 0.01, 0.99)
            return out

    us_binfo = _ConstBinfo(1.0, 10.0)
    opp_binfo = _ConstBinfo(4.0, 40.0)
    lead_model = _EchoLeadModel()
    models = SimpleNamespace(
        binfo_model=us_binfo,
        opponent_binfo_model=opp_binfo,
        lead_suit_model=lead_model,
        lead_nt_model=lead_model,
        ns=1,
        ew=1,
        model_version=3,
        n_cards_bidding=24,
        n_cards_play=32,
    )

    auction = ["1C", "PASS", "1H", "PASS", "PASS", "PASS"]
    hand32 = np.zeros((1, 32), dtype=np.int8)
    hand32[0, :13] = 1

    # RHO observer (leader is partner): leader's partner (idx 1) = us_binfo (1.0), opponents (0, 2) = opp_binfo (4.0)
    s_rho = sampler.get_opening_lead_scores_nn(auction, [False, False], models, hand32, 0, leader_is_partner=True)
    # Declarer observer (leader is opponent): leader's partner (idx 1) = opp_binfo (4.0), opponents (0, 2) = us_binfo (1.0)
    s_decl = sampler.get_opening_lead_scores_nn(auction, [False, False], models, hand32, 0, leader_is_partner=False)

    assert len(seen_b) == 2
    np.testing.assert_allclose(seen_b[0][0, :3], [4.0, 1.0, 4.0], atol=1e-3)
    np.testing.assert_allclose(seen_b[1][0, :3], [1.0, 4.0, 1.0], atol=1e-3)
    assert not np.isclose(s_rho[0], s_decl[0]), "Declarer and RHO lead score caches must not collide"
