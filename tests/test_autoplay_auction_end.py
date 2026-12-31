"""Regression tests for /autoplay auction termination when dealer != North.

Previously, /autoplay checked `pass_count >= 3 and len(auction) >= 4` on an
auction list prefixed with `['PAD_START'] * dealer_i`. Whenever dealer was
E/S/W (`dealer_i >= 1`) and the first three seats passed, `len(auction)` was
already >= 4, so the loop exited before 4th seat got to bid and returned an
incomplete 3-PASS auction.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bidding import bidding  # noqa: E402


def test_auction_over_gives_fourth_seat_a_bid_for_every_dealer():
    for dealer_i in range(4):
        prefix = ["PAD_START"] * dealer_i

        # 1, 2, or 3 opening passes never end the auction.
        assert bidding.auction_over(prefix) is False
        assert bidding.auction_over(prefix + ["PASS"]) is False
        assert bidding.auction_over(prefix + ["PASS", "PASS"]) is False
        assert bidding.auction_over(prefix + ["PASS", "PASS", "PASS"]) is False

        # 4 opening passes pass out the board.
        assert bidding.auction_over(prefix + ["PASS", "PASS", "PASS", "PASS"]) is True

        # 4th-seat opening bid continues until 3 subsequent passes.
        fourth_seat_open = prefix + ["PASS", "PASS", "PASS", "2C"]
        assert bidding.auction_over(fourth_seat_open) is False
        assert bidding.auction_over(fourth_seat_open + ["PASS"]) is False
        assert bidding.auction_over(fourth_seat_open + ["PASS", "PASS"]) is False
        assert bidding.auction_over(fourth_seat_open + ["PASS", "PASS", "PASS"]) is True


def test_auction_over_handles_first_seat_open_and_doubles_for_every_dealer():
    for dealer_i in range(4):
        prefix = ["PAD_START"] * dealer_i

        assert bidding.auction_over(prefix + ["1N", "PASS", "PASS"]) is False
        assert bidding.auction_over(prefix + ["1N", "PASS", "PASS", "PASS"]) is True

        assert bidding.auction_over(prefix + ["1N", "X", "PASS", "PASS"]) is False
        assert bidding.auction_over(prefix + ["1N", "X", "PASS", "PASS", "PASS"]) is True


def test_autoplay_uses_bidding_auction_over():
    src = (SRC_DIR / "gameapi.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    by_name = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    autoplay_src = ast.get_source_segment(src, by_name["autoplay"])

    assert "bidding.auction_over(auction)" in autoplay_src
    assert "pass_count >= 3 and len(auction) >= 4" not in autoplay_src
