"""Build an offline interactive HTML dashboard for per-GP demand loss and GP state indicators."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sim_cfa.config import SimulationConfig, load_config  # noqa: E402
from sim_cfa.data import Dataset, load_dataset  # noqa: E402
from sim_cfa.diagnostics import (  # noqa: E402
    REGIME_LABELS_ZH,
    REGIME_NAMES,
    compute_gp_state_panel,
)
from sim_cfa.environment import generate_realization  # noqa: E402
from sim_cfa.policy import NoRepositioningPolicy, RollingCFAPolicy  # noqa: E402
from sim_cfa.rates import DailyDemandRates  # noqa: E402
from sim_cfa.simulator import EpisodeBinTrace, EpisodeMetrics, run_episode_detailed  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
DEFAULT_OUTPUT = ROOT / "outputs" / "sim_dashboard.html"

FOLD2_START = "2026-04-13"
FOLD2_END = "2026-04-30"
FOLD3_START = "2026-05-06"
FOLD3_END = "2026-05-22"

REPRESENTATIVE_DAYS: tuple[tuple[str, str], ...] = (
    ("2026-03-10", "训练期典型日 · 2026-03-10"),
    ("2026-04-14", "Fold2 验证日 · 2026-04-14"),
    ("2026-04-21", "Fold2 验证高峰 · 2026-04-21"),
    ("2026-04-27", "Fold2 验证日 · 2026-04-27"),
    ("2026-05-12", "Fold3 测试高峰 · 2026-05-12"),
    ("2026-05-22", "Fold3 暴雨低需求 · 2026-05-22"),
)


def _round_list(arr: np.ndarray, decimals: int) -> list[Any]:
    return np.round(arr, decimals).tolist()


def _round_nullable_list(arr: np.ndarray, decimals: int) -> list[list[float | None]]:
    out: list[list[float | None]] = []
    for row in arr:
        out.append([None if not np.isfinite(v) else round(float(v), decimals) for v in row])
    return out


def _build_view_payload(
    view_id: str,
    title: str,
    subtitle: str,
    date_indices: list[int],
    dataset: Dataset,
    config: SimulationConfig,
    nrp_traces: dict[int, EpisodeBinTrace],
    cfa_traces: dict[int, EpisodeBinTrace],
    cfa_metrics: dict[int, EpisodeMetrics],
) -> dict[str, Any]:
    """Aggregate one or multiple days into a compact JSON view with GP state indicators."""
    n_days = len(date_indices)
    dem_bins = np.mean([cfa_traces[i].gp_dem_bins for i in date_indices], axis=0)
    nrp_unmet_bins = np.mean([nrp_traces[i].gp_unmet_bins for i in date_indices], axis=0)
    cfa_unmet_bins = np.mean([cfa_traces[i].gp_unmet_bins for i in date_indices], axis=0)
    repo_bins = np.mean([cfa_traces[i].gp_reposition_bins for i in date_indices], axis=0)
    nrp_inv_bins = np.mean([nrp_traces[i].gp_inv_bins for i in date_indices], axis=0)
    cfa_inv_bins = np.mean([cfa_traces[i].gp_inv_bins for i in date_indices], axis=0)

    mean_pred_dep = np.mean([dataset.gp_pred_dep[i] for i in date_indices], axis=0)
    mean_pred_arr = np.mean([dataset.gp_pred_arr[i] for i in date_indices], axis=0)
    rates = DailyDemandRates(mean_pred_dep, mean_pred_arr, config.operations.slot_duration_min)

    panel, summary = compute_gp_state_panel(
        gp_inv_bins=cfa_inv_bins,
        gp_unmet_bins=cfa_unmet_bins,
        gp_capacity=dataset.gp_capacity,
        rates=rates,
        tau_l=config.cfa.tau_l,
        tau_d=config.cfa.tau_d,
        delta_t=config.operations.delta_t,
        tau_u=config.operations.tau_u,
        vehicle_capacity=config.operations.vehicle_capacity,
    )

    tot_dem = float(dem_bins.sum())
    tot_nrp_u = float(nrp_unmet_bins.sum())
    tot_cfa_u = float(cfa_unmet_bins.sum())
    gp01_nrp_u = float(nrp_unmet_bins[:, 0].sum())
    gp01_cfa_u = float(cfa_unmet_bins[:, 0].sum())
    non_nrp_u = float(nrp_unmet_bins[:, 1:].sum())
    non_cfa_u = float(cfa_unmet_bins[:, 1:].sum())

    mean_wait = float(np.mean([cfa_metrics[i].wait_min for i in date_indices]))
    mean_travel = float(np.mean([cfa_metrics[i].travel_min for i in date_indices]))
    mean_epochs = float(np.mean([cfa_metrics[i].epochs for i in date_indices]))
    mean_enroute = float(np.mean([cfa_metrics[i].total_collected_enroute for i in date_indices]))

    return {
        "id": view_id,
        "title": title,
        "subtitle": subtitle,
        "n_days": n_days,
        "kpis": {
            "demand": round(tot_dem, 2),
            "nrp_unmet": round(tot_nrp_u, 2),
            "cfa_unmet": round(tot_cfa_u, 2),
            "relief": round(tot_nrp_u - tot_cfa_u, 2),
            "nrp_sr_pct": round(100.0 * (1.0 - tot_nrp_u / max(tot_dem, 1e-9)), 2),
            "cfa_sr_pct": round(100.0 * (1.0 - tot_cfa_u / max(tot_dem, 1e-9)), 2),
            "gp01_nrp_unmet": round(gp01_nrp_u, 2),
            "gp01_cfa_unmet": round(gp01_cfa_u, 2),
            "gp01_relief": round(gp01_nrp_u - gp01_cfa_u, 2),
            "non_nrp_unmet": round(non_nrp_u, 2),
            "non_cfa_unmet": round(non_cfa_u, 2),
            "non_relief": round(non_nrp_u - non_cfa_u, 2),
            "wait_min": round(mean_wait, 1),
            "travel_min": round(mean_travel, 1),
            "epochs": round(mean_epochs, 1),
            "enroute": round(mean_enroute, 1),
        },
        "dem_bins": _round_list(dem_bins, 2),
        "nrp_unmet_bins": _round_list(nrp_unmet_bins, 2),
        "cfa_unmet_bins": _round_list(cfa_unmet_bins, 2),
        "repo_bins": _round_list(repo_bins, 2),
        "nrp_inv_bins": _round_list(nrp_inv_bins, 1),
        "cfa_inv_bins": _round_list(cfa_inv_bins, 1),
        "state": {
            "fill_ratio": _round_list(panel.fill_ratio, 3),
            "imbalance_q": _round_list(panel.imbalance_q, 2),
            "shift_balance_q": _round_list(panel.shift_balance_q, 2),
            "shortage_u": _round_list(panel.shortage_u, 1),
            "shortage_risk": _round_list(panel.shortage_risk, 3),
            "tts_min": _round_nullable_list(panel.tts_min, 1),
            "net_drain_30m": _round_list(panel.net_drain_30m, 1),
            "regime": panel.regime.astype(int).tolist(),
        },
        "sys": {
            "regime_counts": summary.regime_counts.astype(int).tolist(),
            "total_deficit": _round_list(summary.total_window_deficit, 1),
            "total_surplus": _round_list(summary.total_harvestable_surplus, 1),
            "l1_imbalance_q": _round_list(summary.network_l1_imbalance_q, 2),
            "gp01_share": _round_list(summary.gp01_cum_unmet_share, 3),
            "top3_share": _round_list(summary.top3_cum_unmet_share, 3),
        },
    }


def _render_dashboard_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    meta = payload["meta"]
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>滚动 CFA 分站分时段需求损失与 GP 实时状态诊断看板</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
    background: #0b1220; color: #e2e8f0; min-height: 100vh;
    display: flex; flex-direction: column;
  }}
  header {{
    padding: 12px 20px; background: #0f172a; border-bottom: 1px solid #1e293b;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
  }}
  header h1 {{ font-size: 16.5px; color: #f8fafc; font-weight: 700; }}
  .sub-badge {{
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: #1e293b; color: #7dd3fc; border: 1px solid #334155;
  }}
  .toolbar {{
    padding: 10px 20px; background: #111c33; border-bottom: 1px solid #1e293b;
    display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
  }}
  .ctrl {{ display: flex; align-items: center; gap: 6px; font-size: 12.5px; color: #cbd5e1; }}
  select, .seg-btn {{
    background: #1e293b; color: #f8fafc; border: 1px solid #334155;
    padding: 5px 10px; border-radius: 6px; font-size: 12.5px; cursor: pointer;
  }}
  .seg-group {{ display: inline-flex; border-radius: 6px; overflow: hidden; }}
  .seg-btn {{ border-radius: 0; border-right: none; }}
  .seg-btn:last-child {{ border-right: 1px solid #334155; }}
  .seg-btn.active {{ background: #0284c7; border-color: #0284c7; color: #fff; font-weight: 600; }}
  .wrap {{ padding: 14px 20px 24px; display: flex; flex-direction: column; gap: 14px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(6, minmax(140px, 1fr)); gap: 10px;
  }}
  .kpi-card {{
    background: #111c33; border: 1px solid #1e293b; border-radius: 10px; padding: 10px 12px;
  }}
  .kpi-card .lbl {{ font-size: 11.5px; color: #94a3b8; }}
  .kpi-card .val {{ font-size: 20px; font-weight: 700; color: #f8fafc; margin-top: 3px; }}
  .kpi-card .sub {{ font-size: 11px; color: #64748b; margin-top: 2px; }}
  .row-2col {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; }}
  .row-state {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; }}
  .card {{
    background: #111c33; border: 1px solid #1e293b; border-radius: 10px;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 8px;
  }}
  .card-head {{
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  }}
  .card-title {{ font-size: 13.5px; font-weight: 700; color: #f8fafc; }}
  .card-hint {{ font-size: 11.5px; color: #94a3b8; }}
  canvas {{ width: 100%; border-radius: 8px; background: #09101d; display: block; }}
  #heatCanvas {{ height: 590px; cursor: pointer; }}
  #decompCanvas {{ height: 270px; }}
  #sysCanvas {{ height: 265px; }}
  #regimeCanvas {{ height: 470px; cursor: pointer; }}
  #gpInvCanvas {{ height: 185px; }}
  #gpImbCanvas {{ height: 175px; }}
  .legend-row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 11.5px; color: #94a3b8; }}
  .swatch {{
    display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px;
    vertical-align: middle;
  }}
  .stat-grid {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
  }}
  .stat-box {{
    background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 7px 9px;
  }}
  .stat-box .sl {{ font-size: 11px; color: #94a3b8; }}
  .stat-box .sv {{ font-size: 15px; font-weight: 700; color: #f8fafc; margin-top: 2px; }}
  .scrubber {{ display: flex; align-items: center; gap: 10px; font-size: 12px; color: #cbd5e1; }}
  input[type=range] {{ flex: 1; accent-color: #38bdf8; cursor: pointer; }}
  .table-wrap {{ overflow-x: auto; max-height: 360px; overflow-y: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{
    padding: 6px 8px; border-bottom: 1px solid #1e293b; text-align: right; white-space: nowrap;
  }}
  th {{
    position: sticky; top: 0; background: #0f172a; color: #94a3b8; cursor: pointer;
    user-select: none; font-weight: 600;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  tr:hover td {{ background: #172540; cursor: pointer; }}
  tr.selected td {{ background: #1e3a5f; color: #fff; font-weight: 600; }}
  .pill {{
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }}
  #tooltip {{
    position: fixed; pointer-events: none; z-index: 99; display: none;
    background: rgba(15, 23, 42, 0.96); border: 1px solid #38bdf8; border-radius: 8px;
    padding: 8px 10px; font-size: 12px; color: #f8fafc; line-height: 1.5;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5); max-width: 280px;
  }}
  @media (max-width: 1180px) {{
    .row-2col, .row-state {{ grid-template-columns: 1fr; }}
    .kpi-grid {{ grid-template-columns: repeat(3, 1fr); }}
  }}
</style>
</head>
<body>
<header>
  <h1>共享单车滚动 CFA · 分站分时段需求损失与 GP 实时状态诊断看板</h1>
  <div class="sub-badge">
    Q={meta['q_cap']} | β={meta['params']['beta']}, μ={meta['params']['mu']},
    η={meta['params']['eta']}, λ={meta['params']['lam']},
    τL={meta['params']['tau_l']}m, τD={meta['params']['tau_d']}m |
    模式={meta['env_mode']} | 预测源={meta['pred_source']}
  </div>
</header>

<div class="toolbar">
  <div class="ctrl">
    <span>数据集 / 日期：</span>
    <select id="viewSel"></select>
  </div>
  <div class="ctrl">
    <span>热力图指标：</span>
    <div class="seg-group" id="metricGroup">
      <button class="seg-btn active" data-val="cfa">CFA 需求损失</button>
      <button class="seg-btn" data-val="nrp">NRP 需求损失</button>
      <button class="seg-btn" data-val="relief">CFA 减缺收益 (NRP−CFA)</button>
    </div>
  </div>
  <div class="ctrl">
    <span>时间粒度：</span>
    <div class="seg-group" id="granGroup">
      <button class="seg-btn active" data-val="slot">8 半小时时段 (30m)</button>
      <button class="seg-btn" data-val="bin">48 精细槽 (5m)</button>
    </div>
  </div>
  <div class="ctrl" style="margin-left:auto;color:#7dd3fc;" id="viewSubtitle"></div>
</div>

<div class="wrap">
  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="row-2col">
    <div class="card">
      <div class="card-head">
        <div class="card-title">1. 30 个 GP × 时段需求损失热力图（按 NRP 损失降序，点击行查看该站状态）</div>
        <div class="card-hint" id="heatHint">单位：辆（悬停看明细）</div>
      </div>
      <canvas id="heatCanvas"></canvas>
    </div>

    <div style="display:flex;flex-direction:column;gap:14px;">
      <div class="card">
        <div class="card-head">
          <div class="card-title">2. 核心枢纽 GP01 vs 其余 29 站分时段损失拆解</div>
          <div class="card-hint">柱状对比 NRP vs CFA</div>
        </div>
        <canvas id="decompCanvas"></canvas>
        <div class="legend-row">
          <span><i class="swatch" style="background:#ef4444"></i>GP01 NRP损失</span>
          <span><i class="swatch" style="background:#f97316"></i>GP01 CFA损失</span>
          <span><i class="swatch" style="background:#64748b"></i>其余29站 NRP损失</span>
          <span><i class="swatch" style="background:#38bdf8"></i>其余29站 CFA损失</span>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title">3. 全网横截面状态演化（五态站点数 & 窗口缺口/可采盈余）</div>
          <div class="card-hint">06:30–10:30 实时动态</div>
        </div>
        <canvas id="sysCanvas"></canvas>
        <div class="legend-row">
          <span><i class="swatch" style="background:#ef4444"></i>缺车中</span>
          <span><i class="swatch" style="background:#f97316"></i>濒危预警</span>
          <span><i class="swatch" style="background:#a855f7"></i>潜缺核心</span>
          <span><i class="swatch" style="background:#22c55e"></i>补给源</span>
          <span><i class="swatch" style="background:#38bdf8"></i>全网窗口缺口 ΣU</span>
        </div>
      </div>
    </div>
  </div>

  <div class="row-state">
    <div class="card">
      <div class="card-head">
        <div class="card-title">4. 30 个 GP × 48 槽五态状态演化矩阵（点击任意格定位站点与时刻）</div>
        <div class="legend-row">
          <span><i class="swatch" style="background:#ef4444"></i>缺车中</span>
          <span><i class="swatch" style="background:#f97316"></i>濒危</span>
          <span><i class="swatch" style="background:#a855f7"></i>潜缺核心</span>
          <span><i class="swatch" style="background:#22c55e"></i>补给源</span>
          <span><i class="swatch" style="background:#334155"></i>平稳</span>
        </div>
      </div>
      <canvas id="regimeCanvas"></canvas>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">5. 单站实时统计状态画像：<span id="selGpLabel" style="color:#38bdf8">GP01</span></div>
        <div class="ctrl">
          <select id="gpSel"></select>
        </div>
      </div>
      <div class="scrubber">
        <span>时刻：</span>
        <input id="timeSlider" type="range" min="0" max="48" step="1" value="0">
        <b id="timeLabel" style="width:95px;text-align:right;color:#f8fafc;">06:30 (0m)</b>
      </div>
      <div class="stat-grid" id="gpStatGrid"></div>
      <div class="card-hint">库存演化（蓝=CFA，灰虚=NRP，绿/红柱=单槽调入/调出量）</div>
      <canvas id="gpInvCanvas"></canvas>
      <div class="card-hint">车容归一化余缺（青=τL前瞻 Δ/Q，紫=全班次 Δ_shift/Q，虚线=0）</div>
      <canvas id="gpImbCanvas"></canvas>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <div class="card-title">6. 30 个 GP 全景损失与统计状态汇总表（点击表头排序，点击行联动定位）</div>
      <div class="card-hint">汇总当前所选视图下的损失、减缺、缺车时长、最短耗尽时间与调度净流量</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-col="id">GP 编号</th>
            <th data-col="cap">容量 q</th>
            <th data-col="dem">借车需求</th>
            <th data-col="nrp_u">NRP 损失</th>
            <th data-col="cfa_u">CFA 损失</th>
            <th data-col="relief">减缺收益</th>
            <th data-col="cfa_sr">CFA 服务率</th>
            <th data-col="stockout_m">缺车时长(m)</th>
            <th data-col="min_tts">最短 TTS(m)</th>
            <th data-col="peak_risk">峰值缺车风险</th>
            <th data-col="net_repo">净调入(辆)</th>
            <th data-col="init_regime">06:30 状态</th>
          </tr>
        </thead>
        <tbody id="gpTableBody"></tbody>
      </table>
    </div>
  </div>
</div>

<div id="tooltip"></div>

<script>
const DATA = {data_json};
const SLOT_LABELS = ['06:30','07:00','07:30','08:00','08:30','09:00','09:30','10:00'];
const REGIME_COLORS = ['#334155', '#22c55e', '#a855f7', '#f97316', '#ef4444'];
const REGIME_ZH = DATA.meta.regime_labels_zh;
const N_GP = DATA.gps.length;

let curViewId = DATA.views[0].id;
let curMetric = 'cfa';
let curGran = 'slot';
let selGp = 0;
let curBin = 0;
let sortCol = 'nrp_u';
let sortAsc = false;
let gpOrder = Array.from({{length: N_GP}}, (_, i) => i);

const viewMap = Object.fromEntries(DATA.views.map(v => [v.id, v]));
const tooltip = document.getElementById('tooltip');

function fmtClock(binIdx) {{
  const m = 390 + binIdx * DATA.meta.tau_u;
  return String(Math.floor(m / 60)).padStart(2, '0') + ':' + String(Math.round(m % 60)).padStart(2, '0');
}}

function aggSlots(mat48) {{
  const out = [];
  for (let s = 0; s < 8; s++) {{
    const row = new Array(N_GP).fill(0);
    for (let k = 0; k < 6; k++) {{
      const src = mat48[s * 6 + k];
      for (let g = 0; g < N_GP; g++) row[g] += src[g];
    }}
    out.push(row);
  }}
  return out;
}}

function setupCanvas(el) {{
  const dpr = window.devicePixelRatio || 1;
  el.width = Math.max(1, Math.floor(el.clientWidth * dpr));
  el.height = Math.max(1, Math.floor(el.clientHeight * dpr));
  return {{ ctx: el.getContext('2d'), W: el.width, H: el.height, dpr }};
}}

function getView() {{ return viewMap[curViewId]; }}

function computeGpOrder(v) {{
  const totals = new Array(N_GP).fill(0);
  for (let b = 0; b < v.nrp_unmet_bins.length; b++) {{
    for (let g = 0; g < N_GP; g++) totals[g] += v.nrp_unmet_bins[b][g];
  }}
  gpOrder = Array.from({{length: N_GP}}, (_, i) => i).sort((a, b) => totals[b] - totals[a] || a - b);
}}

function renderKpis(v) {{
  const k = v.kpis;
  const gp01Share = k.nrp_unmet > 0 ? (100 * k.gp01_nrp_unmet / k.nrp_unmet).toFixed(1) : '0.0';
  const cards = [
    {{ l: '总借车需求 (辆/班次)', v: k.demand.toFixed(1), s: `统计天数: ${{v.n_days}} 天` }},
    {{ l: 'NRP → CFA 需求损失', v: `${{k.nrp_unmet.toFixed(1)}} → ${{k.cfa_unmet.toFixed(1)}}`, s: `减少 ${{k.relief.toFixed(1)}} 辆损失`, c: '#f97316' }},
    {{ l: '系统服务率提升', v: `${{k.cfa_sr_pct.toFixed(2)}}%`, s: `NRP ${{k.nrp_sr_pct.toFixed(2)}}% (+${{(k.cfa_sr_pct-k.nrp_sr_pct).toFixed(2)}}pp)`, c: '#22c55e' }},
    {{ l: '核心枢纽 GP01 损失', v: `${{k.gp01_nrp_unmet.toFixed(1)}} → ${{k.gp01_cfa_unmet.toFixed(1)}}`, s: `占NRP总损失 ${{gp01Share}}% | 减缺 +${{k.gp01_relief.toFixed(1)}}`, c: '#ef4444' }},
    {{ l: '其余 29 站合计损失', v: `${{k.non_nrp_unmet.toFixed(1)}} → ${{k.non_cfa_unmet.toFixed(1)}}`, s: `减缺 +${{k.non_relief.toFixed(1)}} 辆`, c: '#38bdf8' }},
    {{ l: '调度作业与时间分配', v: `${{k.travel_min.toFixed(1)}}m 行驶`, s: `待命 ${{k.wait_min.toFixed(1)}}m | 决策 ${{k.epochs.toFixed(1)}} 步 | 沿途 ${{k.enroute.toFixed(1)}}` }},
  ];
  document.getElementById('kpiGrid').innerHTML = cards.map(c => `
    <div class="kpi-card">
      <div class="lbl">${{c.l}}</div>
      <div class="val" style="${{c.c ? 'color:' + c.c : ''}}">${{c.v}}</div>
      <div class="sub">${{c.s}}</div>
    </div>
  `).join('');
  document.getElementById('viewSubtitle').textContent = v.subtitle;
}}

let heatGeom = null;
function heatColor(val, maxAbs, mode) {{
  if (mode === 'relief') {{
    const t = Math.min(1, Math.abs(val) / Math.max(maxAbs, 1e-6));
    if (Math.abs(val) < 0.05) return '#0f172a';
    if (val > 0) return `rgba(34, 197, 94, ${{(0.15 + 0.80 * Math.sqrt(t)).toFixed(2)}})`;
    return `rgba(244, 63, 94, ${{(0.18 + 0.78 * Math.sqrt(t)).toFixed(2)}})`;
  }}
  if (val < 0.05) return '#0f172a';
  const t = Math.min(1, Math.sqrt(val / Math.max(maxAbs, 1e-6)));
  const r = Math.round(55 + 185 * t);
  const g = Math.round(25 + 95 * (1 - t * 0.75));
  const b = Math.round(35 + 30 * (1 - t));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function renderHeatmap(v) {{
  const el = document.getElementById('heatCanvas');
  const {{ ctx, W, H, dpr }} = setupCanvas(el);
  ctx.clearRect(0, 0, W, H);

  const isSlot = curGran === 'slot';
  const demM = isSlot ? aggSlots(v.dem_bins) : v.dem_bins;
  const nrpM = isSlot ? aggSlots(v.nrp_unmet_bins) : v.nrp_unmet_bins;
  const cfaM = isSlot ? aggSlots(v.cfa_unmet_bins) : v.cfa_unmet_bins;
  const repM = isSlot ? aggSlots(v.repo_bins) : v.repo_bins;
  const nCols = demM.length;

  const vals = Array.from({{length: N_GP}}, (_, r) => {{
    const g = gpOrder[r];
    return Array.from({{length: nCols}}, (_, c) => {{
      if (curMetric === 'nrp') return nrpM[c][g];
      if (curMetric === 'cfa') return cfaM[c][g];
      return nrpM[c][g] - cfaM[c][g];
    }});
  }});

  let maxAbs = 0;
  for (let r = 0; r < N_GP; r++) {{
    for (let c = 0; c < nCols; c++) maxAbs = Math.max(maxAbs, Math.abs(vals[r][c]));
  }}

  const padL = 52 * dpr, padR = 76 * dpr, padT = 26 * dpr, padB = 26 * dpr;
  const gridW = W - padL - padR, gridH = H - padT - padB;
  const cw = gridW / nCols, rh = gridH / N_GP;
  heatGeom = {{ padL, padT, cw, rh, nCols, demM, nrpM, cfaM, repM, vals, isSlot }};

  // Column labels
  ctx.fillStyle = '#94a3b8';
  ctx.font = `${{10 * dpr}}px Microsoft YaHei`;
  ctx.textAlign = 'center';
  for (let c = 0; c < nCols; c++) {{
    if (isSlot || c % 6 === 0) {{
      const lbl = isSlot ? SLOT_LABELS[c] : fmtClock(c);
      ctx.fillText(lbl, padL + (c + 0.5) * cw, padT - 8 * dpr);
    }}
  }}
  ctx.textAlign = 'right';
  ctx.fillText('合计', W - 8 * dpr, padT - 8 * dpr);

  // Cells + row labels + row totals
  const colSums = new Array(nCols).fill(0);
  for (let r = 0; r < N_GP; r++) {{
    const g = gpOrder[r];
    const y = padT + r * rh;
    let rSum = 0;
    for (let c = 0; c < nCols; c++) {{
      const val = vals[r][c];
      rSum += val; colSums[c] += val;
      const x = padL + c * cw;
      ctx.fillStyle = heatColor(val, maxAbs, curMetric);
      ctx.fillRect(x + 0.5 * dpr, y + 0.5 * dpr, cw - 1 * dpr, rh - 1 * dpr);
      if (isSlot && Math.abs(val) >= 0.1) {{
        ctx.fillStyle = '#f8fafc';
        ctx.font = `${{9.5 * dpr}}px Microsoft YaHei`;
        ctx.textAlign = 'center';
        const txt = curMetric === 'relief' ? (val > 0 ? '+' : '') + val.toFixed(1) : val.toFixed(1);
        ctx.fillText(txt, x + cw / 2, y + rh * 0.68);
      }}
    }}
    // Selected row border
    if (g === selGp) {{
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2 * dpr;
      ctx.strokeRect(padL, y, gridW, rh);
    }}
    ctx.fillStyle = g === selGp ? '#38bdf8' : (g === 0 ? '#fca5a5' : '#cbd5e1');
    ctx.font = `${{(g === selGp || g === 0 ? 'bold ' : '')}}${{10 * dpr}}px Microsoft YaHei`;
    ctx.textAlign = 'right';
    ctx.fillText(DATA.gps[g].id, padL - 6 * dpr, y + rh * 0.68);

    ctx.fillStyle = Math.abs(rSum) >= 0.1 ? '#f8fafc' : '#475569';
    ctx.textAlign = 'right';
    const sumTxt = curMetric === 'relief' ? (rSum >= 0 ? '+' : '') + rSum.toFixed(1) : rSum.toFixed(1);
    ctx.fillText(sumTxt, W - 8 * dpr, y + rh * 0.68);
  }}

  // Bottom column totals
  ctx.fillStyle = '#7dd3fc';
  ctx.font = `bold ${{9.5 * dpr}}px Microsoft YaHei`;
  ctx.textAlign = 'center';
  if (isSlot) {{
    for (let c = 0; c < nCols; c++) {{
      const s = colSums[c];
      const txt = curMetric === 'relief' ? (s >= 0 ? '+' : '') + s.toFixed(1) : s.toFixed(1);
      ctx.fillText(txt, padL + (c + 0.5) * cw, H - 8 * dpr);
    }}
  }}
  const grand = colSums.reduce((a, b) => a + b, 0);
  ctx.textAlign = 'right';
  ctx.fillText((curMetric === 'relief' && grand >= 0 ? '+' : '') + grand.toFixed(1), W - 8 * dpr, H - 8 * dpr);
}}

function renderDecomp(v) {{
  const el = document.getElementById('decompCanvas');
  const {{ ctx, W, H, dpr }} = setupCanvas(el);
  ctx.clearRect(0, 0, W, H);
  const nrpS = aggSlots(v.nrp_unmet_bins), cfaS = aggSlots(v.cfa_unmet_bins);
  const g1N = nrpS.map(r => r[0]), g1C = cfaS.map(r => r[0]);
  const otN = nrpS.map(r => r.slice(1).reduce((a, b) => a + b, 0));
  const otC = cfaS.map(r => r.slice(1).reduce((a, b) => a + b, 0));
  const maxY = Math.max(10, ...nrpS.map((_, i) => Math.max(g1N[i] + otN[i], g1C[i] + otC[i]))) * 1.15;

  const padL = 42 * dpr, padR = 14 * dpr, padT = 16 * dpr, padB = 28 * dpr;
  const gw = W - padL - padR, gh = H - padT - padB;
  const py = val => padT + gh * (1 - val / maxY);

  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1 * dpr;
  for (let i = 0; i <= 4; i++) {{
    const y = padT + (gh * i) / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = '#64748b'; ctx.font = `${{9.5 * dpr}}px Microsoft YaHei`; ctx.textAlign = 'right';
    ctx.fillText((maxY * (1 - i / 4)).toFixed(0), padL - 6 * dpr, y + 3 * dpr);
  }}

  const slotW = gw / 8, bw = slotW * 0.34;
  for (let s = 0; s < 8; s++) {{
    const x0 = padL + s * slotW + slotW * 0.12;
    const x1 = x0 + bw + 3 * dpr;
    // NRP stacked (GP01 bottom, Other top)
    const h1n = (g1N[s] / maxY) * gh, hon = (otN[s] / maxY) * gh;
    ctx.fillStyle = '#ef4444'; ctx.fillRect(x0, padT + gh - h1n, bw, h1n);
    ctx.fillStyle = '#64748b'; ctx.fillRect(x0, padT + gh - h1n - hon, bw, hon);
    // CFA stacked
    const h1c = (g1C[s] / maxY) * gh, hoc = (otC[s] / maxY) * gh;
    ctx.fillStyle = '#f97316'; ctx.fillRect(x1, padT + gh - h1c, bw, h1c);
    ctx.fillStyle = '#38bdf8'; ctx.fillRect(x1, padT + gh - h1c - hoc, bw, hoc);

    ctx.fillStyle = '#94a3b8'; ctx.font = `${{9.5 * dpr}}px Microsoft YaHei`; ctx.textAlign = 'center';
    ctx.fillText(SLOT_LABELS[s], padL + (s + 0.5) * slotW, H - 8 * dpr);
  }}
}}

function renderSysChart(v) {{
  const el = document.getElementById('sysCanvas');
  const {{ ctx, W, H, dpr }} = setupCanvas(el);
  ctx.clearRect(0, 0, W, H);
  const rc = v.sys.regime_counts;
  const def = v.sys.total_deficit;
  const nT = rc.length;
  const padL = 36 * dpr, padR = 44 * dpr, padT = 14 * dpr, padB = 26 * dpr;
  const gw = W - padL - padR, gh = H - padT - padB;
  const px = i => padL + (i / (nT - 1)) * gw;

  // Stacked area for non-balanced regimes (STOCKOUT, CRITICAL, WATCH_HUB, SURPLUS)
  const order = [4, 3, 2, 1];
  const maxC = N_GP;
  const base = new Array(nT).fill(0);
  for (const code of order) {{
    ctx.fillStyle = REGIME_COLORS[code] + '99';
    ctx.beginPath();
    for (let i = 0; i < nT; i++) {{
      const y = padT + gh * (1 - (base[i] + rc[i][code]) / maxC);
      i === 0 ? ctx.moveTo(px(i), y) : ctx.lineTo(px(i), y);
    }}
    for (let i = nT - 1; i >= 0; i--) {{
      const y = padT + gh * (1 - base[i] / maxC);
      ctx.lineTo(px(i), y);
    }}
    ctx.closePath(); ctx.fill();
    for (let i = 0; i < nT; i++) base[i] += rc[i][code];
  }}

  // Overlay Total Window Deficit line (right axis)
  const maxDef = Math.max(20, ...def) * 1.15;
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.2 * dpr;
  ctx.beginPath();
  for (let i = 0; i < nT; i++) {{
    const y = padT + gh * (1 - def[i] / maxDef);
    i === 0 ? ctx.moveTo(px(i), y) : ctx.lineTo(px(i), y);
  }}
  ctx.stroke();

  // Current bin vertical marker
  ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 1.5 * dpr; ctx.setLineDash([4 * dpr, 3 * dpr]);
  ctx.beginPath(); ctx.moveTo(px(curBin), padT); ctx.lineTo(px(curBin), padT + gh); ctx.stroke();
  ctx.setLineDash([]);

  // Axes labels
  ctx.fillStyle = '#94a3b8'; ctx.font = `${{9 * dpr}}px Microsoft YaHei`;
  ctx.textAlign = 'right';
  ctx.fillText('30站', padL - 4 * dpr, padT + 8 * dpr);
  ctx.fillText('0', padL - 4 * dpr, padT + gh);
  ctx.textAlign = 'left'; ctx.fillStyle = '#38bdf8';
  ctx.fillText(maxDef.toFixed(0) + '辆', W - padR + 4 * dpr, padT + 8 * dpr);
  ctx.fillText('0', W - padR + 4 * dpr, padT + gh);
  ctx.textAlign = 'center'; ctx.fillStyle = '#94a3b8';
  for (let s = 0; s <= 8; s += 2) {{
    ctx.fillText(fmtClock(s * 6), px(s * 6), H - 8 * dpr);
  }}
}}

let regimeGeom = null;
function renderRegimeMatrix(v) {{
  const el = document.getElementById('regimeCanvas');
  const {{ ctx, W, H, dpr }} = setupCanvas(el);
  ctx.clearRect(0, 0, W, H);
  const reg = v.state.regime;
  const nT = reg.length;
  const padL = 50 * dpr, padR = 12 * dpr, padT = 22 * dpr, padB = 14 * dpr;
  const gw = W - padL - padR, gh = H - padT - padB;
  const cw = gw / nT, rh = gh / N_GP;
  regimeGeom = {{ padL, padT, cw, rh, nT }};

  ctx.fillStyle = '#94a3b8'; ctx.font = `${{9.5 * dpr}}px Microsoft YaHei`; ctx.textAlign = 'center';
  for (let b = 0; b < nT; b += 6) {{
    ctx.fillText(fmtClock(b), padL + (b + 0.5) * cw, padT - 6 * dpr);
  }}

  for (let r = 0; r < N_GP; r++) {{
    const g = gpOrder[r];
    const y = padT + r * rh;
    for (let b = 0; b < nT; b++) {{
      ctx.fillStyle = REGIME_COLORS[reg[b][g]];
      ctx.fillRect(padL + b * cw, y + 0.5 * dpr, cw - 0.4 * dpr, rh - 1 * dpr);
    }}
    if (g === selGp) {{
      ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2 * dpr;
      ctx.strokeRect(padL, y, gw, rh);
    }}
    ctx.fillStyle = g === selGp ? '#38bdf8' : '#cbd5e1';
    ctx.font = `${{(g === selGp ? 'bold ' : '')}}${{9.5 * dpr}}px Microsoft YaHei`;
    ctx.textAlign = 'right';
    ctx.fillText(DATA.gps[g].id, padL - 6 * dpr, y + rh * 0.72);
  }}

  // Highlight selected time column
  ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 1.6 * dpr;
  ctx.strokeRect(padL + curBin * cw, padT, cw, gh);
}}

function renderSelectedGp(v) {{
  const g = selGp;
  const gInfo = DATA.gps[g];
  const st = v.state;
  const regCode = st.regime[curBin][g];
  const invNow = v.cfa_inv_bins[curBin][g];
  const fillPct = (st.fill_ratio[curBin][g] * 100).toFixed(1);
  const imb = st.imbalance_q[curBin][g];
  const shImb = st.shift_balance_q[curBin][g];
  const uVal = st.shortage_u[curBin][g];
  const riskPct = (st.shortage_risk[curBin][g] * 100).toFixed(1);
  const tts = st.tts_min[curBin][g];
  const drain = st.net_drain_30m[curBin][g];

  document.getElementById('selGpLabel').textContent = `${{gInfo.id}}（容量 ${{gInfo.cap}} 辆）`;
  document.getElementById('gpSel').value = String(g);
  document.getElementById('timeSlider').value = String(curBin);
  document.getElementById('timeLabel').textContent = `${{fmtClock(curBin)}} (${{curBin * DATA.meta.tau_u}}m)`;

  const boxes = [
    {{ l: '当前库存 / 填充率 ρ', v: `${{invNow.toFixed(1)}} / ${{gInfo.cap}} (${{fillPct}}%)` }},
    {{ l: '前瞻 / 全班次车容余缺 (×Q)', v: `${{imb >= 0 ? '+' : ''}}${{imb.toFixed(2)}}Q / ${{shImb >= 0 ? '+' : ''}}${{shImb.toFixed(2)}}Q`, c: shImb < -1 ? '#f97316' : '#22c55e' }},
    {{ l: '窗口缺车 U / 风险率 ψ', v: `${{uVal.toFixed(1)}} 辆 (${{riskPct}}%)`, c: uVal >= 5 ? '#ef4444' : '#e2e8f0' }},
    {{ l: '预计耗尽时间 TTS', v: tts === null ? '班次内安全' : `${{tts.toFixed(1)}} min`, c: (tts !== null && tts <= 30) ? '#ef4444' : '#38bdf8' }},
    {{ l: '瞬时净流失速率 r (30m)', v: `${{drain >= 0 ? '+' : ''}}${{drain.toFixed(1)}} 辆/半时` }},
    {{ l: '五态运行分类', v: `<span class="pill" style="background:${{REGIME_COLORS[regCode]}}">${{REGIME_ZH[regCode]}}</span>` }},
  ];
  document.getElementById('gpStatGrid').innerHTML = boxes.map(b => `
    <div class="stat-box">
      <div class="sl">${{b.l}}</div>
      <div class="sv" style="${{b.c ? 'color:' + b.c : ''}}">${{b.v}}</div>
    </div>
  `).join('');

  // Inventory chart (CFA vs NRP + reposition bars)
  const el1 = document.getElementById('gpInvCanvas');
  const {{ ctx: c1, W: W1, H: H1, dpr }} = setupCanvas(el1);
  c1.clearRect(0, 0, W1, H1);
  const cfaInv = v.cfa_inv_bins.map(r => r[g]);
  const nrpInv = v.nrp_inv_bins.map(r => r[g]);
  const rep = v.repo_bins.map(r => r[g]);
  const maxI = Math.max(20, ...cfaInv, ...nrpInv) * 1.15;
  const pL = 38 * dpr, pR = 12 * dpr, pT = 12 * dpr, pB = 22 * dpr;
  const gw1 = W1 - pL - pR, gh1 = H1 - pT - pB;
  const px1 = i => pL + (i / (cfaInv.length - 1)) * gw1;
  const py1 = val => pT + gh1 * (1 - val / maxI);

  // Reposition bars at bottom
  const maxR = Math.max(20, ...rep.map(Math.abs));
  for (let b = 0; b < rep.length; b++) {{
    if (Math.abs(rep[b]) < 0.05) continue;
    const bh = (Math.abs(rep[b]) / maxR) * (gh1 * 0.35);
    c1.fillStyle = rep[b] > 0 ? 'rgba(34,197,94,0.45)' : 'rgba(239,68,68,0.45)';
    c1.fillRect(px1(b), pT + gh1 - bh, gw1 / rep.length, bh);
  }}

  const drawSeries = (arr, col, dash) => {{
    c1.save(); c1.strokeStyle = col; c1.lineWidth = 2 * dpr;
    if (dash) c1.setLineDash(dash);
    c1.beginPath();
    arr.forEach((val, i) => i ? c1.lineTo(px1(i), py1(val)) : c1.moveTo(px1(i), py1(val)));
    c1.stroke(); c1.restore();
  }};
  drawSeries(nrpInv, '#64748b', [4 * dpr, 3 * dpr]);
  drawSeries(cfaInv, '#38bdf8', null);
  c1.strokeStyle = '#fbbf24'; c1.lineWidth = 1.4 * dpr;
  c1.beginPath(); c1.moveTo(px1(curBin), pT); c1.lineTo(px1(curBin), pT + gh1); c1.stroke();

  c1.fillStyle = '#94a3b8'; c1.font = `${{9 * dpr}}px Microsoft YaHei`; c1.textAlign = 'right';
  c1.fillText(maxI.toFixed(0), pL - 4 * dpr, pT + 8 * dpr);
  c1.fillText('0', pL - 4 * dpr, pT + gh1);
  c1.textAlign = 'center';
  for (let s = 0; s <= 8; s += 2) c1.fillText(fmtClock(s * 6), px1(s * 6), H1 - 6 * dpr);

  // Imbalance chart (imbalance_q vs shift_balance_q)
  const el2 = document.getElementById('gpImbCanvas');
  const {{ ctx: c2, W: W2, H: H2 }} = setupCanvas(el2);
  c2.clearRect(0, 0, W2, H2);
  const imbS = st.imbalance_q.map(r => r[g]);
  const shS = st.shift_balance_q.map(r => r[g]);
  const minV = Math.min(-1, ...imbS, ...shS) * 1.1;
  const maxV = Math.max(1, ...imbS, ...shS) * 1.1;
  const gw2 = W2 - pL - pR, gh2 = H2 - pT - pB;
  const px2 = i => pL + (i / (imbS.length - 1)) * gw2;
  const py2 = val => pT + gh2 * (1 - (val - minV) / (maxV - minV));

  // Zero line
  c2.strokeStyle = '#475569'; c2.lineWidth = 1 * dpr; c2.setLineDash([4 * dpr, 3 * dpr]);
  c2.beginPath(); c2.moveTo(pL, py2(0)); c2.lineTo(W2 - pR, py2(0)); c2.stroke();
  c2.setLineDash([]);

  const drawSeries2 = (arr, col) => {{
    c2.strokeStyle = col; c2.lineWidth = 2 * dpr; c2.beginPath();
    arr.forEach((val, i) => i ? c2.lineTo(px2(i), py2(val)) : c2.moveTo(px2(i), py2(val)));
    c2.stroke();
  }};
  drawSeries2(shS, '#a855f7');
  drawSeries2(imbS, '#22d3ee');
  c2.strokeStyle = '#fbbf24'; c2.lineWidth = 1.4 * dpr;
  c2.beginPath(); c2.moveTo(px2(curBin), pT); c2.lineTo(px2(curBin), pT + gh2); c2.stroke();

  c2.fillStyle = '#94a3b8'; c2.font = `${{9 * dpr}}px Microsoft YaHei`; c2.textAlign = 'right';
  c2.fillText(maxV.toFixed(1) + 'Q', pL - 4 * dpr, pT + 8 * dpr);
  c2.fillText(minV.toFixed(1) + 'Q', pL - 4 * dpr, pT + gh2);
  c2.textAlign = 'center';
  for (let s = 0; s <= 8; s += 2) c2.fillText(fmtClock(s * 6), px2(s * 6), H2 - 6 * dpr);
}}

function renderTable(v) {{
  const rows = DATA.gps.map((gInfo, g) => {{
    let dem = 0, nrpU = 0, cfaU = 0, netRepo = 0, soBins = 0, peakRisk = 0, minTts = Infinity;
    for (let b = 0; b < v.dem_bins.length; b++) {{
      dem += v.dem_bins[b][g];
      nrpU += v.nrp_unmet_bins[b][g];
      cfaU += v.cfa_unmet_bins[b][g];
      netRepo += v.repo_bins[b][g];
      if (v.state.regime[b][g] === 4) soBins += 1;
      peakRisk = Math.max(peakRisk, v.state.shortage_risk[b][g]);
      const tv = v.state.tts_min[b][g];
      if (tv !== null && tv < minTts) minTts = tv;
    }}
    return {{
      g, id: gInfo.id, cap: gInfo.cap, dem, nrp_u: nrpU, cfa_u: cfaU,
      relief: nrpU - cfaU, cfa_sr: dem > 0 ? 100 * (1 - cfaU / dem) : 100,
      stockout_m: soBins * DATA.meta.tau_u,
      min_tts: isFinite(minTts) ? minTts : 9999,
      peak_risk: peakRisk * 100, net_repo: netRepo,
      init_regime: v.state.regime[0][g],
    }};
  }});

  rows.sort((a, b) => {{
    const av = a[sortCol], bv = b[sortCol];
    if (typeof av === 'string') return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
    return sortAsc ? av - bv : bv - av;
  }});

  const tbody = document.getElementById('gpTableBody');
  tbody.innerHTML = rows.map(r => `
    <tr class="${{r.g === selGp ? 'selected' : ''}}" data-gp="${{r.g}}">
      <td><b>${{r.id}}</b></td>
      <td>${{r.cap}}</td>
      <td>${{r.dem.toFixed(1)}}</td>
      <td>${{r.nrp_u.toFixed(1)}}</td>
      <td style="color:${{r.cfa_u > 5 ? '#fca5a5' : '#e2e8f0'}}">${{r.cfa_u.toFixed(1)}}</td>
      <td style="color:${{r.relief > 0.1 ? '#4ade80' : (r.relief < -0.1 ? '#fb7185' : '#94a3b8')}}">${{r.relief >= 0 ? '+' : ''}}${{r.relief.toFixed(1)}}</td>
      <td>${{r.cfa_sr.toFixed(1)}}%</td>
      <td>${{r.stockout_m.toFixed(0)}}</td>
      <td>${{r.min_tts < 9000 ? r.min_tts.toFixed(1) : '—'}}</td>
      <td>${{r.peak_risk.toFixed(1)}}%</td>
      <td>${{r.net_repo >= 0 ? '+' : ''}}${{r.net_repo.toFixed(1)}}</td>
      <td><span class="pill" style="background:${{REGIME_COLORS[r.init_regime]}}">${{REGIME_ZH[r.init_regime]}}</span></td>
    </tr>
  `).join('');

  tbody.querySelectorAll('tr').forEach(tr => {{
    tr.onclick = () => {{ selGp = Number(tr.dataset.gp); renderAll(); }};
  }});
}}

function renderAll() {{
  const v = getView();
  computeGpOrder(v);
  renderKpis(v);
  renderHeatmap(v);
  renderDecomp(v);
  renderSysChart(v);
  renderRegimeMatrix(v);
  renderSelectedGp(v);
  renderTable(v);
}}

// Initialize selectors & interactions
const viewSel = document.getElementById('viewSel');
DATA.views.forEach(v => {{
  const opt = document.createElement('option');
  opt.value = v.id; opt.textContent = v.title;
  viewSel.appendChild(opt);
}});
viewSel.onchange = e => {{ curViewId = e.target.value; renderAll(); }};

const gpSel = document.getElementById('gpSel');
DATA.gps.forEach((g, idx) => {{
  const opt = document.createElement('option');
  opt.value = String(idx); opt.textContent = `${{g.id}} (cap ${{g.cap}})`;
  gpSel.appendChild(opt);
}});
gpSel.onchange = e => {{ selGp = Number(e.target.value); renderAll(); }};

document.getElementById('timeSlider').oninput = e => {{
  curBin = Number(e.target.value);
  const v = getView();
  renderSysChart(v);
  renderRegimeMatrix(v);
  renderSelectedGp(v);
}};

document.querySelectorAll('#metricGroup .seg-btn').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('#metricGroup .seg-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active'); curMetric = btn.dataset.val; renderHeatmap(getView());
  }};
}});
document.querySelectorAll('#granGroup .seg-btn').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('#granGroup .seg-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active'); curGran = btn.dataset.val; renderHeatmap(getView());
  }};
}});
document.querySelectorAll('th[data-col]').forEach(th => {{
  th.onclick = () => {{
    const col = th.dataset.col;
    sortAsc = sortCol === col ? !sortAsc : false;
    sortCol = col; renderTable(getView());
  }};
}});

// Heatmap hover & click
const heatEl = document.getElementById('heatCanvas');
heatEl.onmousemove = e => {{
  if (!heatGeom) return;
  const rect = heatEl.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const x = (e.clientX - rect.left) * dpr, y = (e.clientY - rect.top) * dpr;
  const c = Math.floor((x - heatGeom.padL) / heatGeom.cw);
  const r = Math.floor((y - heatGeom.padT) / heatGeom.rh);
  if (r < 0 || r >= N_GP || c < 0 || c >= heatGeom.nCols) {{ tooltip.style.display = 'none'; return; }}
  const g = gpOrder[r];
  const dem = heatGeom.demM[c][g], nrpU = heatGeom.nrpM[c][g], cfaU = heatGeom.cfaM[c][g];
  const rep = heatGeom.repM[c][g], rel = nrpU - cfaU;
  const sr = dem > 0 ? (100 * (1 - cfaU / dem)).toFixed(1) + '%' : '100.0%';
  const tLbl = heatGeom.isSlot ? `${{SLOT_LABELS[c]}}–${{fmtClock((c + 1) * 6)}}` : `${{fmtClock(c)}}–${{fmtClock(c + 1)}}`;
  tooltip.innerHTML = `
    <b>${{DATA.gps[g].id}} · ${{tLbl}}</b><br>
    借车需求：${{dem.toFixed(2)}} 辆<br>
    NRP 损失：${{nrpU.toFixed(2)}} 辆<br>
    CFA 损失：${{cfaU.toFixed(2)}} 辆（服务率 ${{sr}}）<br>
    减缺收益：<b>${{rel >= 0 ? '+' : ''}}${{rel.toFixed(2)}}</b> 辆<br>
    调度净调入：${{rep >= 0 ? '+' : ''}}${{rep.toFixed(2)}} 辆
  `;
  tooltip.style.display = 'block';
  tooltip.style.left = Math.min(window.innerWidth - 290, e.clientX + 14) + 'px';
  tooltip.style.top = Math.min(window.innerHeight - 160, e.clientY + 14) + 'px';
}};
heatEl.onmouseleave = () => {{ tooltip.style.display = 'none'; }};
heatEl.onclick = e => {{
  if (!heatGeom) return;
  const rect = heatEl.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const r = Math.floor(((e.clientY - rect.top) * dpr - heatGeom.padT) / heatGeom.rh);
  if (r >= 0 && r < N_GP) {{ selGp = gpOrder[r]; renderAll(); }}
}};

// Regime matrix click
const regEl = document.getElementById('regimeCanvas');
regEl.onclick = e => {{
  if (!regimeGeom) return;
  const rect = regEl.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const c = Math.floor(((e.clientX - rect.left) * dpr - regimeGeom.padL) / regimeGeom.cw);
  const r = Math.floor(((e.clientY - rect.top) * dpr - regimeGeom.padT) / regimeGeom.rh);
  if (r >= 0 && r < N_GP && c >= 0 && c < regimeGeom.nT) {{
    selGp = gpOrder[r]; curBin = c; renderAll();
  }}
}};

window.addEventListener('resize', renderAll);
renderAll();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--oof-csv", type=Path, default=None)
    parser.add_argument(
        "--env-mode", choices=("historical_replay", "poisson_mc"), default="historical_replay"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    cfg_run = replace(cfg, environment=replace(cfg.environment, mode=args.env_mode))
    cfg_run.validate()

    paths = (
        replace(cfg_run.paths, gp_pred_override_csv=args.oof_csv)
        if args.oof_csv is not None
        else cfg_run.paths
    )
    ds = load_dataset(paths)
    pred_source = args.oof_csv.name if args.oof_csv is not None else "HW8_insample"

    nrp_pol = NoRepositioningPolicy(cfg_run.operations)
    cfa_pol = RollingCFAPolicy(ds, cfg_run.operations, cfg_run.depot, cfg_run.cfa)

    nrp_traces: dict[int, EpisodeBinTrace] = {}
    cfa_traces: dict[int, EpisodeBinTrace] = {}
    cfa_metrics: dict[int, EpisodeMetrics] = {}

    for d_idx in range(ds.n_dates):
        real = generate_realization(ds, d_idx, replication=0, config=cfg_run)
        _, _, t_nrp = run_episode_detailed(
            ds, d_idx, real, nrp_pol, cfg_run, record_trajectory=False
        )
        m_cfa, _, t_cfa = run_episode_detailed(
            ds, d_idx, real, cfa_pol, cfg_run, record_trajectory=False
        )
        nrp_traces[d_idx] = t_nrp
        cfa_traces[d_idx] = t_cfa
        cfa_metrics[d_idx] = m_cfa

    all_idx = list(range(ds.n_dates))
    fold2_idx = [i for i, d in enumerate(ds.dates) if FOLD2_START <= d <= FOLD2_END]
    fold3_idx = [i for i, d in enumerate(ds.dates) if FOLD3_START <= d <= FOLD3_END]

    view_specs: list[tuple[str, str, str, list[int]]] = [
        ("all_57d", "全 57 工作日均值", f"{ds.dates[0]} ~ {ds.dates[-1]} (57天均值)", all_idx),
        ("fold2_val", "Fold 2 验证集均值 (14天)", f"{FOLD2_START} ~ {FOLD2_END} (14天均值)", fold2_idx),
        ("fold3_test", "Fold 3 测试集均值 (14天)", f"{FOLD3_START} ~ {FOLD3_END} (14天均值)", fold3_idx),
    ]
    for d_str, label in REPRESENTATIVE_DAYS:
        if d_str in ds.date_to_idx:
            view_specs.append((f"day_{d_str}", label, f"单日回放：{d_str}", [ds.date_to_idx[d_str]]))

    views = [
        _build_view_payload(
            vid, title, sub, idxs, ds, cfg_run, nrp_traces, cfa_traces, cfa_metrics
        )
        for vid, title, sub, idxs in view_specs
        if idxs
    ]

    payload = {
        "meta": {
            "q_cap": cfg_run.operations.vehicle_capacity,
            "tau_u": cfg_run.operations.tau_u,
            "env_mode": cfg_run.environment.mode,
            "pred_source": pred_source,
            "regime_names": list(REGIME_NAMES),
            "regime_labels_zh": list(REGIME_LABELS_ZH),
            "params": {
                "beta": cfg_run.cfa.beta,
                "mu": cfg_run.cfa.mu,
                "eta": cfg_run.cfa.eta,
                "lam": cfg_run.cfa.lam,
                "tau_l": cfg_run.cfa.tau_l,
                "tau_d": cfg_run.cfa.tau_d,
                "phi": cfg_run.cfa.phi,
            },
        },
        "gps": [
            {"id": ds.gp_ids[i], "cap": int(ds.gp_capacity[i]), "init": int(ds.gp_initial[i])}
            for i in range(ds.n_gp)
        ],
        "views": views,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    html = _render_dashboard_html(payload)
    args.output.write_text(html, encoding="utf-8")
    size_kb = args.output.stat().st_size / 1024.0
    print(
        f"Built dashboard: {args.output} ({size_kb:.1f} KB, {len(views)} views) "
        f"in {time.perf_counter() - t0:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
