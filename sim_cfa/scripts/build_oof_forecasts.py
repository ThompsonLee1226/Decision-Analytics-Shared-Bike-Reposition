"""Generate zero-leakage expanding-window OOF GP forecasts from the HW8 zip archive.

Must be run with a Python environment that has `xgboost` installed, e.g.:
    D:\\anaconda\\envs\\computer-vision\\python.exe sim_cfa/scripts/build_oof_forecasts.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HW8_ZIP = (
    ROOT.parent / "restricted_zgc_data" / "HW8_新版GP_Arc_Path_Patch_需求预测_20261127.zip"
)
DEFAULT_OUT = ROOT / "outputs" / "gp_oof_predictions.csv"


def _decode_zip_name(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 0x800:
        return info.filename
    return info.filename.encode("cp437").decode("gbk")


def _extract_forecast_tree(hw8_zip: Path, dest_dir: Path) -> tuple[Path, dict]:
    """Extract only forecast/ files into a temporary directory and read pipeline_checks.json."""
    checks: dict = {}
    with zipfile.ZipFile(hw8_zip, "r") as zf:
        for info in zf.infolist():
            name = _decode_zip_name(info)
            if info.is_dir():
                continue
            if name.endswith("validation/pipeline_checks.json"):
                checks = json.loads(zf.read(info).decode("utf-8"))
                continue
            marker = "/forecast/"
            idx = name.find(marker)
            if idx == -1:
                continue
            rel = name[idx + len(marker) :]
            # Skip large prebuilt runs/ outputs; we only need configs/, src/, data/training/
            if rel.startswith("runs/"):
                continue
            target = dest_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
    return dest_dir, checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hw8-zip", type=Path, default=DEFAULT_HW8_ZIP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    if not args.hw8_zip.exists():
        raise FileNotFoundError(f"HW8 zip not found: {args.hw8_zip}")

    with tempfile.TemporaryDirectory(prefix="hw8_oof_") as tmp:
        fdir, checks = _extract_forecast_tree(args.hw8_zip, Path(tmp))
        sys.path.insert(0, str(fdir / "src"))

        from bike_forecast import bundle_20261117 as bundle
        from bike_forecast import metrics as bf_metrics
        from bike_forecast.cli import load_inputs
        from bike_forecast.features import RainTable
        from bike_forecast.train_gp import backtest

        inputs = load_inputs(fdir / "configs" / "training.yaml")
        gp_panel = bundle.gp_frame(inputs.counts, inputs.membership, inputs.days)
        rain = RainTable().fit(inputs.weather)
        oof = backtest(gp_panel, rain)

    # Verify OOF Poisson deviance against pipeline_checks.json
    oof["deviance"] = bf_metrics.poisson_deviance_rows(oof["y"].to_numpy(), oof["pred"].to_numpy())
    summary = {}
    for ch, grp in oof.groupby("channel_name", sort=False):
        unit_mean_dev = float(grp.groupby("unit")["deviance"].mean().mean())
        row_mae = float((grp["pred"] - grp["y"]).abs().mean())
        summary[str(ch)] = {
            "poisson_deviance": round(unit_mean_dev, 6),
            "mae": round(row_mae, 6),
            "n_rows": int(len(grp)),
        }

    # Pivot to wide format matching gp_predictions.csv + fold column
    dep = oof[oof["channel_name"] == "departures"][["unit", "date", "slot", "fold", "pred"]].rename(
        columns={"unit": "gp_id", "pred": "departure"}
    )
    arr = oof[oof["channel_name"] == "arrivals"][["unit", "date", "slot", "fold", "pred"]].rename(
        columns={"unit": "gp_id", "pred": "arrival"}
    )
    merged = dep.merge(arr, on=["gp_id", "date", "slot", "fold"], how="inner", validate="1:1")
    merged["date"] = pd.to_datetime(merged["date"]).dt.strftime("%Y-%m-%d")
    merged = merged.sort_values(["date", "slot", "gp_id"]).reset_index(drop=True)

    # Sanity checks: finite, non-negative, 42 OOF days x 8 slots x 30 GPs = 10,080 rows
    assert len(merged) == 42 * 8 * 30, f"Expected 10,080 OOF rows, got {len(merged)}"
    assert np.isfinite(merged[["departure", "arrival"]].to_numpy()).all()
    assert (merged[["departure", "arrival"]].to_numpy() >= 0.0).all()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)

    fold_ranges = (
        merged.groupby("fold")["date"]
        .agg(["min", "max", "nunique"])
        .reset_index()
        .to_dict(orient="records")
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "rows": int(len(merged)),
                "folds": fold_ranges,
                "oof_metrics": summary,
                "pipeline_checks_oof": checks.get("oof_selected_model_metrics"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
