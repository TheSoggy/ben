"""Regression test for /explain and /explain_auction when use_bba = False
but BBA is enabled for consult/rollout/ace-asking (e.g. botbid24 prod config).
"""

import ast
from pathlib import Path
from types import SimpleNamespace


def _load_bba_available():
    src = Path(__file__).resolve().parents[1] / "src" / "gameapi.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_bba_available":
            mod = ast.Module(body=[node], type_ignores=[])
            ns = {}
            exec(compile(mod, str(src), "exec"), ns)
            return ns["_bba_available"]
    raise AssertionError("_bba_available helper missing from src/gameapi.py")


def test_bba_available_when_consult_or_rollout_enabled():
    bba_available = _load_bba_available()

    # Production botbid24 config: use_bba=False, consult/rollout/aces=True
    botbid_models = SimpleNamespace(
        use_bba=False,
        consult_bba=True,
        use_bba_rollout=True,
        use_bba_to_count_aces=True,
    )
    assert bba_available(botbid_models) is True

    # Pure BBA config
    assert bba_available(SimpleNamespace(use_bba=True)) is True

    # Fully disabled (or failed BBA init at startup, which zeroes all 4 flags)
    disabled = SimpleNamespace(
        use_bba=False,
        consult_bba=False,
        use_bba_rollout=False,
        use_bba_to_count_aces=False,
    )
    assert bba_available(disabled) is False


def test_explain_routes_use_bba_available_guard():
    src = (Path(__file__).resolve().parents[1] / "src" / "gameapi.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    by_name = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for route_fn in ("explain", "explain_auction"):
        fn_src = ast.get_source_segment(src, by_name[route_fn])
        assert "_bba_available(req_models)" in fn_src
        assert "if not req_models.use_bba:" not in fn_src
