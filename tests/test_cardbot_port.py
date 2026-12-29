"""Unit tests for the pure-ONNX CardBot v3 port (fork safety, zero-TF, per-request MP, LRU bounds)."""

from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import cardscoring
import conf as ben_conf
from cardbot.encoder import (
    K_NT,
    ben_card_to_cb,
    ben_strain_to_cb,
    canon_suit,
    cb_card_to_ben,
    trick_winner_idx,
)
from cardbot.role import cardbot_role
from cardbot.sampler import HiddenSampler


def test_cardbot_role_gating_and_no_tf_import() -> None:
    assert "tensorflow" not in sys.modules
    # Off by default when cardbot is None
    m_off = SimpleNamespace(cardbot=None, cardbot_use_declaring=True, cardbot_use_defending=True)
    assert cardbot_role(m_off, 3, 0) is None
    assert cardbot_role(m_off, 0, 0) is None

    # Declarer-only hybrid
    m_decl = SimpleNamespace(
        cardbot=object(),
        cardbot_use_declaring=True,
        cardbot_use_defending=False,
        cardbot_start_trick=1,
        cardbot_stop_trick=13,
        cardbot_own_pick=False,
        cardbot_ben_dd_declaring=False,
        cardbot_ben_dd_defending=False,
    )
    assert cardbot_role(m_decl, 1, 0) == "alone"
    assert cardbot_role(m_decl, 3, 5) == "alone"
    assert cardbot_role(m_decl, 0, 0) is None
    assert cardbot_role(m_decl, 2, 5) is None
    assert cardbot_role(m_decl, 3, 13) is None


def test_encoder_and_sampler_roundtrip() -> None:
    for c52 in range(52):
        assert cb_card_to_ben(ben_card_to_cb(c52)) == c52
    assert ben_card_to_cb(0) == 51
    assert ben_card_to_cb(51) == 0
    assert ben_strain_to_cb(0) == K_NT
    assert ben_strain_to_cb(1) == 3
    for s in range(4):
        assert canon_suit(s, s) == 0
    assert trick_winner_idx([0, 12, 39], 3) == 2
    assert trick_winner_idx([0, 12, 39], K_NT) == 1

    unseen_clubs = (1 << 0) | (1 << 1) | (1 << 2)
    unseen_diamonds = sum(1 << (13 + r) for r in range(7))
    unseen = unseen_clubs | unseen_diamonds
    played = ((1 << 52) - 1) ^ unseen
    samp = HiddenSampler(
        observer=0,
        declarer=2,
        dummy_visible=True,
        known_masks={0: 0, 2: 0},
        played_mask=played,
        hand_counts=[0, 5, 0, 5],
        void_suits=[0, 1 << 0, 0, 0],
    )
    assert samp.count() == float(math.comb(7, 5))
    assert len(samp.enumerate(100)) == 21


def test_cardbot_config_effective_weights() -> None:
    from cardbot.engine import CardbotConfig

    cfg_sym = CardbotConfig(play_weight=0.5, lead_weight=0.5)
    assert cfg_sym.effective_play_weight(True) == 0.5
    assert cfg_sym.effective_play_weight(False) == 0.5
    assert cfg_sym.effective_lead_weight(True) == 0.5
    assert cfg_sym.effective_lead_weight(False) == 0.5

    cfg_asym = CardbotConfig(
        play_weight=0.5,
        play_weight_declaring=0.0,
        lead_weight=0.5,
        lead_weight_declaring=0.0,
    )
    assert cfg_asym.effective_play_weight(True) == 0.0
    assert cfg_asym.effective_play_weight(False) == 0.5
    assert cfg_asym.effective_lead_weight(True) == 0.0
    assert cfg_asym.effective_lead_weight(False) == 0.5


def test_cardbot_engine_uses_shared_onnx_config_and_bounded_lru() -> None:
    from cardbot.engine import CardbotConfig, CardbotEngine
    from nn import onnx_config

    engine = CardbotEngine(CardbotConfig(worlds=10, pool=2), base_path=str(REPO_ROOT))
    assert "tensorflow" not in sys.modules

    # All 4 sessions must come from nn.onnx_config.create_session (cached in _SESSION_CACHE)
    for rel in (
        "models/onnx/cardbot_v3_fast_suit.onnx",
        "models/onnx/cardbot_v3_fast_nt.onnx",
        "models/onnx/cardbot_v3_belief_suit.onnx",
        "models/onnx/cardbot_v3_belief_nt.onnx",
    ):
        real = os.path.realpath(str(REPO_ROOT / rel))
        assert real in onnx_config._SESSION_CACHE

    # Bounded _bidinfo_cache LRU cap
    engine._bidinfo_cache_max = 4

    class FakeBinfo:
        def pred_fun(self, A):
            b, t, _ = A.shape
            return np.zeros((b, t, 3), dtype=np.float32), np.zeros((b, t, 12), dtype=np.float32)

    fake_models = SimpleNamespace(
        binfo_model=FakeBinfo(),
        n_cards_bidding=24,
        ns=1,
        ew=1,
        model_version=3,
    )
    for mask_i in range(10):
        res = engine._get_bidinfo(
            auction=["1N", "PASS", "3N", "PASS", "PASS", "PASS"],
            vuln=[False, False],
            seat_nesw=2,
            initial_own_mask=(1 << mask_i),
            models=fake_models,
        )
        assert res is not None and res.shape == (15,)
    assert len(engine._bidinfo_cache) <= 4

    # Bounded _auc_ll_cache LRU cap
    engine._auc_ll_max_ctx = 2
    engine._auc_ll_max_hands = 3
    for ctx_i in range(5):
        hands = np.eye(4, 24, dtype=np.float32)
        vals = engine._cached_auc_ll_rows(("ctx", ctx_i), hands, lambda arr: np.arange(arr.shape[0], dtype=np.float64))
        assert vals.shape == (4,)
    assert len(engine._auc_ll_cache) <= 2
    for d in engine._auc_ll_cache.values():
        assert len(d) <= 3


def test_per_request_matchpoint_does_not_mutate_shared_models() -> None:
    from cardbot.engine import CardbotConfig, CardbotEngine

    engine = CardbotEngine(CardbotConfig(worlds=4, pool=1, play_weight=0.0, lead_weight=0.0), base_path=str(REPO_ROOT))
    base_models = SimpleNamespace(
        matchpoint=False,
        binfo_model=None,
        bidder_model=None,
        opponent_model=None,
        n_cards_bidding=24,
        n_cards_play=32,
    )
    mp_models = copy.copy(base_models)
    mp_models.matchpoint = True

    class FakeDDS:
        def solve(self, strain_i, leader_i, current_trick, hands_pbn, solutions, purpose=""):
            # Two legal cards for S (declarer, seat 2): 2C (cb=0 -> ben=51) and 3C (cb=1 -> ben=50)
            n = len(hands_pbn)
            return {51: [1] * n, 50: [0] * n}

    # Trick 12 (11 tricks completed -> 2 cards left per seat, 4 cards total hidden)
    # Use a tiny legal state where S holds 2C,3C; N holds 4C,5C; E/W hold 6C..9C
    played_tricks52 = []
    # Build 11 dummy completed tricks from non-club-low cards (cards 0..43 in BEN code)
    for t in range(11):
        played_tricks52.append([t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3])
    # Remaining 8 cards are BEN 44..51 (cb 0..7):
    # S (declarer, seat 2) holds cb 0,1; N (dummy, seat 0) holds cb 2,3; W/E hold cb 4..7
    own_mask = (1 << 0) | (1 << 1)
    dummy_mask = (1 << 2) | (1 << 3)

    ev_imp = engine._evaluate(
        seat_nesw=2,
        contract="3NS",
        is_decl_vuln=False,
        vuln=[False, False],
        auction=[],
        own_mask=own_mask,
        dummy_mask=dummy_mask,
        decl_mask=own_mask,
        dummy_visible=True,
        tricks52=played_tricks52,
        current_trick52=[],
        models=base_models,
        sampler=None,
        dds=FakeDDS(),
        rng=np.random.default_rng(7),
    )
    ev_mp = engine._evaluate(
        seat_nesw=2,
        contract="3NS",
        is_decl_vuln=False,
        vuln=[False, False],
        auction=[],
        own_mask=own_mask,
        dummy_mask=dummy_mask,
        decl_mask=own_mask,
        dummy_visible=True,
        tricks52=played_tricks52,
        current_trick52=[],
        models=mp_models,
        sampler=None,
        dds=FakeDDS(),
        rng=np.random.default_rng(7),
    )
    assert ev_imp.matchpoint is False
    assert ev_mp.matchpoint is True
    assert base_models.matchpoint is False


def test_new_configs_parse_correctly() -> None:
    base_cfg = ben_conf.load(str(REPO_ROOT / "src/config/bridgearena_api_onnx_v2.conf"))
    assert base_cfg.has_section("cardbot")
    assert base_cfg.getboolean("cardbot", "cardbot_use_declaring") is True
    assert base_cfg.getboolean("cardbot", "cardbot_use_defending") is True
    assert base_cfg.getboolean("cardbot", "cardbot_use_lead") is False
    assert base_cfg.getint("cardbot", "worlds") == 50
    assert base_cfg.getboolean("models", "use_bba") is False
    assert base_cfg.getint("sampling", "sample_hands_auction") == 24

    decl_cfg = ben_conf.load(str(REPO_ROOT / "src/config/bridgearena_api_onnx_v2_cb_decl.conf"))
    assert decl_cfg.getboolean("cardbot", "cardbot_use_declaring") is True
    assert decl_cfg.getboolean("cardbot", "cardbot_use_defending") is False
    assert decl_cfg.getboolean("cardbot", "cardbot_use_lead") is False
    assert decl_cfg.getint("cardbot", "worlds") == 50
    assert decl_cfg.getint("cardbot", "pool") == 6
    assert decl_cfg.getfloat("cardbot", "play_weight") == 0.0
    assert decl_cfg.getfloat("cardbot", "lead_weight") == 0.0

    all_cfg = ben_conf.load(str(REPO_ROOT / "src/config/bridgearena_api_onnx_v2_cb_all.conf"))
    assert all_cfg.getboolean("cardbot", "cardbot_use_declaring") is True
    assert all_cfg.getboolean("cardbot", "cardbot_use_defending") is True
    assert all_cfg.getboolean("cardbot", "cardbot_use_lead") is False
    assert all_cfg.getint("cardbot", "worlds") == 50
    assert all_cfg.getint("cardbot", "pool") == 6
    assert all_cfg.getfloat("cardbot", "play_weight") == 0.5
    assert all_cfg.getfloat("cardbot", "play_weight_declaring") == 0.0
    assert all_cfg.getfloat("cardbot", "lead_weight") == 0.5
    assert all_cfg.getfloat("cardbot", "lead_weight_declaring") == 0.0


def test_cardscoring_empty_guard() -> None:
    class DummyDDS:
        def expected_tricks_dds_probability(self, dd, p):
            return {}

        def p_made_target(self, target):
            return lambda dd: {}

    res, (claim_cards, max_v) = cardscoring.score_dd_solved(
        {}, [1.0], True,
        contract="3NS", player_i=3, n_tricks_taken=0,
        score_by_tricks_taken=[0] * 14, matchpoint=False,
        use_real_imp_or_mp=True, dds=DummyDDS(), weighted_make=True,
    )
    assert res == {}
    assert claim_cards == []
    assert max_v == 0
