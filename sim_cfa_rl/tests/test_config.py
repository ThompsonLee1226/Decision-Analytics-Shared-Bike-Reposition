"""Data-free tests for RL config loading and path resolution."""

from pathlib import Path

from cfa_rl.config import load_rl_config

_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rl_default.yaml"


def test_load_and_resolve():
    cfg = load_rl_config(_CONFIG)
    assert Path(cfg["sim"]["config"]).is_absolute()
    assert Path(cfg["sim"]["oof_csv"]).is_absolute()
    assert Path(cfg["evaluation"]["out_dir"]).is_absolute()
    assert cfg["param_space"]["track"] == "core_hub_8d"
    assert "fold2" in cfg["folds"] and "fold3" in cfg["folds"]
    assert len(cfg["folds"]["fold2"]) == 2


def test_compare_yamls_resolved():
    cfg = load_rl_config(_CONFIG)
    for entry in cfg["evaluation"]["compare_yamls"]:
        assert Path(entry).is_absolute()
