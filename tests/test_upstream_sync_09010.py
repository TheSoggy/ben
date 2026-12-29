"""Regression tests for upstream v0.9.0.1-v0.9.0.10 sync and EPBot 8744 upgrade."""

import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

BEN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(BEN_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def test_epbot_version_is_8744_and_all_five_cards_parse():
    from bba import cc_registry
    from bba.BBA import BBABotBid

    prev = os.environ.get("BEN_HOME")
    os.environ["BEN_HOME"] = BEN_ROOT
    try:
        cc_registry.verify_all()
        dll = BBABotBid.get_dll()
        epbot = dll["EPBot"]()
        assert epbot.version() == 8744
    finally:
        if prev is None:
            os.environ.pop("BEN_HOME", None)
        else:
            os.environ["BEN_HOME"] = prev


def test_bba_bid_hand_fourth_seat_opens_after_three_passes():
    """Upstream 359579b9 fix: P-P-P must let 4th seat open instead of ending as pass-out."""
    from bba import cc_registry
    from bba.BBA import BBABotBid

    prev = os.environ.get("BEN_HOME")
    os.environ["BEN_HOME"] = BEN_ROOT
    try:
        cc = cc_registry.path_for("gib_bbo")
        # Dealer = N (0); N passes, E passes, we are S (2) passing -> W (3) holds a huge 20-HCP hand.
        # deal format is our hand first (S), then LHO (W), partner (N), RHO (E).
        s_hand = "8742.963.754.862"
        w_hand = "AKQ9.AKQ8.AK3.95"
        n_hand = "T65.T74.Q96.JT43"
        e_hand = "J3.J52.JT82.AKQ7"
        bot = BBABotBid(cc, cc, 2, s_hand, [False, False], 0, False, False)
        deal = f"N:{s_hand} {w_hand} {n_hand} {e_hand}"
        result = bot.bid_hand(["PASS", "PASS", "PASS"], deal)
        assert len(result) > 3, f"4th seat did not get to act: {result}"
        assert result[3] != "PASS", f"Expected 4th seat with 20 HCP to open, got: {result}"
    finally:
        if prev is None:
            os.environ.pop("BEN_HOME", None)
        else:
            os.environ["BEN_HOME"] = prev


def test_bba_init_player_sets_opponents_system_consistently_across_all_seats():
    """Upstream 359579b9 fix: _init_player maps we/they from self.position, not seat index."""
    from bba import cc_registry
    from bba.BBA import BBABotBid

    prev = os.environ.get("BEN_HOME")
    os.environ["BEN_HOME"] = BEN_ROOT
    try:
        acol_cc = cc_registry.path_for("acol")
        prec_cc = cc_registry.path_for("precision")
        # South (seat 2, NS) plays Acol; EW opponents play Precision
        bot = BBABotBid(acol_cc, prec_cc, 2, "AKQ9.AKQ8.AK3.95", [False, False], 0, False, False)
        bot._ensure_all_players()
        # Every seat's EPBot must agree that C_NS is our system (Acol) and C_WE is their system (Precision)
        ns_names = {p.system_name(bot.C_NS) for p in bot.players}
        ew_names = {p.system_name(bot.C_WE) for p in bot.players}
        assert len(ns_names) == 1, f"Inconsistent NS system across seats: {ns_names}"
        assert len(ew_names) == 1, f"Inconsistent EW system across seats: {ew_names}"
        assert ns_names != ew_names
    finally:
        if prev is None:
            os.environ.pop("BEN_HOME", None)
        else:
            os.environ["BEN_HOME"] = prev


def test_openinglead_accepts_ace_from_four_plus_card_suit_vs_suit():
    from openinglead.openinglead import validate_lead

    assert validate_lead("A974", "A", "suit", False)[0] is True
    assert validate_lead("A9742", "A", "suit", False)[0] is True
    assert validate_lead("A97", "A", "suit", False)[0] is True


def test_predict_binfo_merged_combines_our_partner_and_opponent_lho_rho():
    import binary

    class _ConstBinfo:
        def __init__(self, hcp_val, shp_val):
            self.hcp_val = hcp_val
            self.shp_val = shp_val

        def pred_fun(self, A):
            b, t = A.shape[0], A.shape[1]
            return (
                np.full((b, t, 3), self.hcp_val, dtype=np.float32),
                np.full((b, t, 12), self.shp_val, dtype=np.float32),
            )

    ours = _ConstBinfo(1.0, 10.0)
    theirs = _ConstBinfo(2.0, 20.0)
    models = SimpleNamespace(binfo_model=ours, opponent_binfo_model=theirs)
    A = np.zeros((2, 3, 193), dtype=np.float32)

    p_hcp, p_shp = binary._predict_binfo_merged(A, models)
    assert np.all(p_hcp[..., 0] == 2.0)  # LHO from opponent
    assert np.all(p_hcp[..., 1] == 1.0)  # Partner from ours
    assert np.all(p_hcp[..., 2] == 2.0)  # RHO from opponent
    assert np.all(p_shp[..., 0:4] == 20.0)
    assert np.all(p_shp[..., 4:8] == 10.0)
    assert np.all(p_shp[..., 8:12] == 20.0)


def test_botbid_they_escape_undoubled():
    from botbidder import BotBid

    # Opponents bid 1S (doubled), run to 2C (doubled), run to 2D -> PASS PASS -> us to act
    assert BotBid.they_escape_undoubled(["1S", "X", "PASS", "PASS", "2C", "X", "PASS", "PASS", "2D", "PASS", "PASS"])
    # Only ran once -> False
    assert not BotBid.they_escape_undoubled(["1S", "X", "PASS", "PASS", "2C", "PASS", "PASS"])
    # Already doubled -> False
    assert not BotBid.they_escape_undoubled(["1S", "X", "PASS", "PASS", "2C", "X", "PASS", "PASS", "2D", "X", "PASS", "PASS"])


def test_botbid_dd_cache_deduplicates_repeated_solves():
    from bidding import bidding
    from botbidder import BotBid

    calls = []

    class _FakeDDS:
        def solve(self, strain, leader, current_trick, hands_pbn, solutions, purpose=None):
            calls.append((strain, leader, tuple(hands_pbn)))
            return {"max": [4 for _ in hands_pbn]}

    bot = object.__new__(BotBid)
    bot.seat = 0
    bot.verbose = False
    bot.ddsolver = _FakeDDS()
    bot.dd_cache = {}

    pbn = ["N:AKQ.AKQ.AKQ.AKQJ T98.T98.T98.T987 654.654.654.6543 32.32.32.2"]
    auc = np.array([[bidding.BID2ID["1N"], bidding.BID2ID["PASS"], bidding.BID2ID["PASS"], bidding.BID2ID["PASS"]]])

    bot.expected_tricks_dd(pbn, auc, "1N")
    bot.expected_tricks_dd(pbn, auc, "1N")
    assert len(calls) == 1, f"Expected second solve to hit dd_cache, got {len(calls)} calls"


def test_carding_pip_leads_and_cards_equivalent():
    import binary
    import carding

    # Attitude NT: doubleton leads top (8 from 82); Qxx leads lowest (3 from Q73)
    models = SimpleNamespace(lead_from_pips_nt="attitude", lead_from_pips_suit="135")
    hand_dbl = binary.parse_hand_f(52)("82.AKQJ.AKQ.AKQJ")[0]
    card = carding.select_right_card(hand_dbl, 7, np.random.default_rng(0), "3NN", models, False)
    assert card == 6  # S8 (index 6 in spades: A=0,K=1,Q=2,J=3,T=4,9=5,8=6)

    hand_qxx = binary.parse_hand_f(52)("Q73.AKQ.AKQ.AKQJ")[0]
    card = carding.select_right_card(hand_qxx, 7, np.random.default_rng(0), "3NN", models, False)
    assert card == 11  # S3 (index 11)

    # 135 in NT and 24 in suit both select deterministic pip cards
    models_135_24 = SimpleNamespace(lead_from_pips_nt="135", lead_from_pips_suit="24")
    hand_4 = binary.parse_hand_f(52)("K852.AKQ.AKQ.AKQ")[0]
    assert carding.select_right_card(hand_4, 7, np.random.default_rng(0), "3NN", models_135_24, False) == 9  # 3rd best = S5
    assert carding.select_right_card(hand_4, 7, np.random.default_rng(0), "4HN", models_135_24, False) == 12  # 4th best = S2

    assert carding.cards_equivalent("K", "Q", "JT9") is True
    assert carding.cards_equivalent("K", "J", "QT9") is False


def test_util_sample_keys_matches_convert_to_probability_with_weight():
    from util import convert_to_probability_with_weight, sample_keys

    states = [np.zeros((2, 1, 32), dtype=np.int8) for _ in range(4)]
    states[0][0, 0, 0] = 1
    states[0][1, 0, 1] = 1
    keys = sample_keys(states)
    assert len(keys) == 2 and keys[0] != keys[1]
    counts = {keys[0]: 3, keys[1]: 1}
    probs = convert_to_probability_with_weight(
        np.ones(2), states, counts, np.ones(2), np.ones(2), quality=0.0
    )
    assert np.allclose(probs, [0.75, 0.25])


def test_gameapi_hand_problem_and_parse_vuln():
    import ast

    # Extract hand_problem and parse_vuln directly from gameapi.py without booting Flask/TF
    with open(os.path.join(SRC_DIR, "gameapi.py"), "r") as f:
        tree = ast.parse(f.read())
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("hand_problem", "parse_vuln"):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "gameapi.py", "exec"), ns)

    hand_problem = ns["hand_problem"]
    parse_vuln = ns["parse_vuln"]

    assert hand_problem("AKQ9.AKQ8.AK3.95") is None
    assert hand_problem("AKQ9.AKQ8.AK3.9") is not None  # 12 cards
    assert hand_problem("AKQJT9876543...Z") is not None  # invalid rank
    assert hand_problem("AAQ9.AKQ8.AK3.95") is not None  # duplicate card
    assert hand_problem("AKQ9.AKQ8.AK3") is not None  # 3 suits

    assert parse_vuln("NS") == [True, False]
    assert parse_vuln("All") == [True, True]
    assert parse_vuln("") == [False, False]
    with pytest.raises(ValueError):
        parse_vuln("INVALID")
