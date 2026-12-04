#!/usr/bin/env python3
"""Generate all 5 publication-quality figures for Lab 4 from raw CSVs."""

import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
IMG = ROOT / "lab-report" / "images"
IMG.mkdir(parents=True, exist_ok=True)


def load_csv(name):
    with open(RES / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def fig1_width_queues():
    w_rows = load_csv("lab4_width")
    r_rows = load_csv("lab4_rob")
    l_rows = load_csv("lab4_lq")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Width vs Cycles & l1d_mlp
    ax1 = axes[0]
    widths = [int(r["width"]) for r in w_rows]
    w_cyc_m = [float(r["cycles"]) / 1e6 for r in w_rows]
    w_mlp = [float(r["l1d_mlp"]) for r in w_rows]
    x = np.arange(len(widths))
    bars = ax1.bar(x, w_cyc_m, width=0.52, color="#3b82f6", alpha=0.85, label="Cycles (M)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(w) for w in widths])
    ax1.set_xlabel("发射宽度 (width)")
    ax1.set_ylabel("执行周期数 (百万 cycles)", color="#1d4ed8")
    ax1.set_title("(a) 发射宽度与性能 / L1D MLP (qnn)")
    ax1.set_ylim(0, 6.8)
    for b, c in zip(bars, w_rows):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14,
                 f"{float(c['cycles'])/1e6:.2f}M\nIPC={float(c['ipc']):.2f}",
                 ha="center", va="bottom", fontsize=7.5)
    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x, w_mlp, "o-", color="#dc2626", lw=2.0, ms=6, label="l1d_mlp")
    ax1_r.set_ylabel("L1D 访存级并行度 (l1d_mlp)", color="#dc2626")
    ax1_r.set_ylim(0, 19)
    for xi, m in zip(x, w_mlp):
        ax1_r.annotate(f"{m:.2f}", (xi, m), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=7.5, color="#b91c1c")

    # Panel B: ROB vs Cycles & ROBFullEvents
    ax2 = axes[1]
    robs = [int(r["rob"]) for r in r_rows]
    r_cyc_m = [float(r["cycles"]) / 1e6 for r in r_rows]
    r_full_k = [float(r["rob_full_events"]) / 1e3 for r in r_rows]
    xr = np.arange(len(robs))
    bars2 = ax2.bar(xr, r_cyc_m, width=0.52, color="#10b981", alpha=0.85)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([str(v) for v in robs])
    ax2.set_xlabel("ROB 容量 (numROBEntries)")
    ax2.set_ylabel("执行周期数 (百万 cycles)", color="#047857")
    ax2.set_title("(b) ROB 容量扩容与阻塞事件")
    ax2.set_ylim(0, 2.95)
    for b, v in zip(bars2, r_cyc_m):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{v:.2f}M",
                 ha="center", va="bottom", fontsize=7.5)
    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(xr, r_full_k, "s--", color="#d97706", lw=2.0, ms=6)
    ax2_r.set_ylabel("ROBFullEvents (千次)", color="#b45309")
    ax2_r.set_ylim(-30, 740)
    for xi, v in zip(xr, r_full_k):
        off = (16, -6) if xi == 0 else ((16, -4) if xi == 1 else (0, 8))
        ax2_r.annotate(f"{v:.0f}K" if v >= 1 else f"{int(v*1000)}", (xi, v),
                       textcoords="offset points", xytext=off,
                       ha="center", fontsize=7.5, color="#92400e", fontweight="bold")

    # Panel C: LQ vs l1d_mlp (explicitly required line chart) & Cycles
    ax3 = axes[2]
    lqs = [int(r["lq"]) for r in l_rows]
    l_mlp = [float(r["l1d_mlp"]) for r in l_rows]
    l_cyc_m = [float(r["cycles"]) / 1e6 for r in l_rows]
    xl = np.arange(len(lqs))
    bars3 = ax3.bar(xl, l_cyc_m, width=0.52, color="#8b5cf6", alpha=0.35, label="Cycles (M)")
    ax3.set_xticks(xl)
    ax3.set_xticklabels([str(v) for v in lqs])
    ax3.set_xlabel("Load 队列容量 (LQEntries)")
    ax3.set_ylabel("执行周期数 (百万 cycles)", color="#6d28d9")
    ax3.set_title("(c) LQ 容量与 l1d_mlp 折线 (任务 2b 必绘图)")
    ax3.set_ylim(0, 3.15)
    ax3_r = ax3.twinx()
    ax3_r.grid(False)
    ax3_r.plot(xl, l_mlp, "o-", color="#e11d48", lw=2.4, ms=7, label="l1d_mlp")
    ax3_r.set_ylabel("L1D 访存级并行度 (l1d_mlp)", color="#be123c")
    ax3_r.set_ylim(0, 19.5)
    for xi, m, cyc in zip(xl, l_mlp, l_cyc_m):
        off = (10, -12) if xi < 2 else (0, 8)
        ax3_r.annotate(f"MLP={m:.2f}", (xi, m), textcoords="offset points", xytext=off,
                       ha="center", fontsize=7.5, color="#be123c", fontweight="bold")
        ax3.text(xi, cyc + 0.05, f"{cyc:.2f}M", ha="center", va="bottom", fontsize=7.2, color="#5b21b6")

    fig.tight_layout()
    fig.savefig(IMG / "fig1_width_queues.png")
    plt.close(fig)


def fig2_iq_control_bottleneck():
    iq_lq64 = load_csv("lab4_iq")
    iq_nolq = load_csv("lab4_iq_nolq")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))
    iqs = [int(r["iq"]) for r in iq_lq64]
    x = np.arange(len(iqs))
    w = 0.36

    # Panel A: Cycles comparison
    c_64 = [float(r["cycles"]) / 1e6 for r in iq_lq64]
    c_32 = [float(r["cycles"]) / 1e6 for r in iq_nolq]
    ax1 = axes[0]
    b1 = ax1.bar(x - w / 2, c_32, w, color="#94a3b8", label="对照组: 默认 LQ=32")
    b2 = ax1.bar(x + w / 2, c_64, w, color="#2563eb", label="实验组: 放开 LQ=64")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"IQ={v}" for v in iqs])
    ax1.set_ylabel("执行周期数 (百万 cycles)")
    ax1.set_title("(a) IQ 扩容对性能的影响: 是否放开 LQ=64 对照")
    ax1.set_ylim(0, 2.75)
    ax1.legend(loc="upper right", fontsize=8.5)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.3f}M",
                 ha="center", va="bottom", fontsize=7.3, color="#475569")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.3f}M",
                 ha="center", va="bottom", fontsize=7.3, color="#1d4ed8", fontweight="bold")

    # Panel B: Bottleneck migration FullEvents (normalized or clear grouped bars in K)
    ax2 = axes[1]
    iq_f_64 = [float(r["iq_full_events"]) / 1e3 for r in iq_lq64]
    rob_f_64 = [float(r["rob_full_events"]) / 1e3 for r in iq_lq64]
    lq_f_32 = [float(r["lq_full_events"]) / 1e3 for r in iq_nolq]

    ax2.plot(x, iq_f_64, "o-", color="#2563eb", lw=2.2, ms=6, label="IQFullEvents (LQ=64)")
    ax2.plot(x, rob_f_64, "s-", color="#059669", lw=2.2, ms=6, label="ROBFullEvents (LQ=64)")
    ax2.plot(x, lq_f_32, "^--", color="#dc2626", lw=2.0, ms=6, label="LQFullEvents (对照组 LQ=32)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"IQ={v}" for v in iqs])
    ax2.set_ylabel("队列满阻塞次数 (千次 FullEvents)")
    ax2.set_title("(b) 瓶颈转移轨迹: LQ 掩盖 vs ROB 接管")
    ax2.set_ylim(-40, 1340)
    ax2.legend(loc="upper right", fontsize=8.2)
    for xi, v in zip(x, iq_f_64):
        off = (0, -13) if xi == 3 else (0, 8)
        ax2.annotate(f"{v:.1f}K", (xi, v), textcoords="offset points", xytext=off,
                     ha="center", fontsize=7.5, color="#1d4ed8")
    for xi, v in zip(x, lq_f_32):
        if v > 1:
            ax2.annotate(f"LQ满 {v:.1f}K", (xi, v), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=7.5, color="#b91c1c")
    ax2.annotate(f"ROB接管 {rob_f_64[-1]:.1f}K", (x[-1], rob_f_64[-1]),
                 textcoords="offset points", xytext=(-24, 15),
                 ha="center", fontsize=7.8, color="#047857", fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG / "fig2_iq_control_bottleneck.png")
    plt.close(fig)


def fig3_bp_qnn_vs_branchy():
    q_rows = load_csv("lab4_bp_qnn")
    b0 = load_csv("lab4_branchy0")
    b1 = load_csv("lab4_branchy1")
    b2 = load_csv("lab4_branchy2")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: qnn across 6 predictors (normalized to local=1.0 to show flatness)
    ax1 = axes[0]
    names = [r["bp"] for r in q_rows]
    q_cyc_m = [float(r["cycles"]) / 1e6 for r in q_rows]
    q_mr = [float(r["bp_miss_rate"]) * 100 for r in q_rows]
    x = np.arange(len(names))
    b = ax1.bar(x, q_cyc_m, width=0.55, color="#0ea5e9", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("执行周期数 (百万 cycles)")
    ax1.set_title("(a) qnn 上各分支预测器 (几乎无差别)")
    ax1.set_ylim(0.95, 1.15)
    for bar, mr, cy in zip(b, q_mr, q_cyc_m):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                 f"{cy:.3f}M\n({mr:.2f}%)", ha="center", va="bottom", fontsize=7.0)

    # Panel B: branchy modes 0, 1, 2 cycles
    ax2 = axes[1]
    b_names = [r["bp"] for r in b0]
    xb = np.arange(len(b_names))
    w = 0.26
    m0_c = [float(r["cycles"]) / 1e6 for r in b0]
    m1_c = [float(r["cycles"]) / 1e6 for r in b1]
    m2_c = [float(r["cycles"]) / 1e6 for r in b2]
    ax2.bar(xb - w, m0_c, w, color="#f97316", label="mode 0 (随机)")
    ax2.bar(xb, m1_c, w, color="#10b981", label="mode 1 (已排序)")
    ax2.bar(xb + w, m2_c, w, color="#6366f1", label="mode 2 (周期 7)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_names, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("执行周期数 (百万 cycles)")
    ax2.set_title("(b) branchy 三种数据分布执行周期对比")
    ax2.set_ylim(0, 3.35)
    ax2.legend(loc="upper right", fontsize=8.0)
    ax2.text(0 + w, m2_c[0] + 0.07, f"{m2_c[0]:.2f}M", ha="center", fontsize=7.2, color="#4338ca", fontweight="bold")
    ax2.text(2 + w, m2_c[2] + 0.07, f"{m2_c[2]:.2f}M", ha="center", fontsize=7.2, color="#4338ca")

    # Panel C: branchy bp_miss_rate (%)
    ax3 = axes[2]
    m0_r = [float(r["bp_miss_rate"]) * 100 for r in b0]
    m1_r = [float(r["bp_miss_rate"]) * 100 for r in b1]
    m2_r = [float(r["bp_miss_rate"]) * 100 for r in b2]
    ax3.bar(xb - w, m0_r, w, color="#f97316", label="mode 0 (随机)")
    ax3.bar(xb, m1_r, w, color="#10b981", label="mode 1 (已排序)")
    ax3.bar(xb + w, m2_r, w, color="#6366f1", label="mode 2 (周期 7)")
    ax3.set_xticks(xb)
    ax3.set_xticklabels(b_names, rotation=20, ha="right", fontsize=8.5)
    ax3.set_ylabel("总分支误预测率 (%)")
    ax3.set_title("(c) branchy 各预测器误预测率 (%)")
    ax3.set_ylim(0, 50)
    ax3.legend(loc="upper right", fontsize=8.0)
    for xi, r0, r2 in zip(xb, m0_r, m2_r):
        ax3.text(xi - w, r0 + 0.8, f"{r0:.1f}%", ha="center", fontsize=6.8, color="#c2410c")
        if r2 > 1.0:
            ax3.text(xi + w, r2 + 0.8, f"{r2:.1f}%", ha="center", fontsize=6.8, color="#4338ca", fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG / "fig3_bp_qnn_vs_branchy.png")
    plt.close(fig)


def fig4_task4_lag_and_wxbp():
    lag2 = load_csv("lab4_lag")
    lag0 = load_csv("lab4_lag0")
    wxbp = load_csv("lab4_wxbp")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Inner-if misprediction rate k/7 vs width (mode 2) & mode 0 control
    ax1 = axes[0]
    ws = [int(r["width"]) for r in lag2]
    x = np.arange(len(ws))
    inner2 = [float(r["bp_mispredicts"]) / 204800.0 * 100 for r in lag2]
    total2 = [float(r["bp_miss_rate"]) * 100 for r in lag2]
    total0 = [float(r["bp_miss_rate"]) * 100 for r in lag0]

    ax1.plot(x, inner2, "o-", color="#7c3aed", lw=2.3, ms=6.5, label="mode 2 内层 if 误预测率 (k/7)")
    ax1.plot(x, total2, "s--", color="#3b82f6", lw=1.8, ms=5.5, label="mode 2 总 bp_miss_rate")
    ax1.plot(x, total0, "^:", color="#ef4444", lw=2.0, ms=6, label="mode 0 对照组总 bp_miss_rate")
    ax1.axhline(400.0 / 7.0, color="#6b7280", ls=":", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(w) for w in ws])
    ax1.set_xlabel("发射宽度 (width)")
    ax1.set_ylabel("误预测率 (%)")
    ax1.set_title("(a) 延迟更新效应: k/7 阶梯跃迁 vs 随机对照")
    ax1.set_ylim(18, 96)
    ax1.set_xlim(-0.4, len(ws) - 0.5)
    ax1.legend(loc="center right", fontsize=7.5)
    for xi, v in zip(x, inner2):
        k = round(v / 100 * 7)
        off = (14, 9) if xi == 0 else (0, 8)
        ax1.annotate(f"{k}/7 ({v:.1f}%)", (xi, v), textcoords="offset points", xytext=off,
                     ha="center", fontsize=7.3, color="#5b21b6", fontweight="bold")

    # Panel B: Cycles of mode 2 showing width 2 -> 4 inversion
    ax2 = axes[1]
    c2 = [float(r["cycles"]) / 1e6 for r in lag2]
    c0 = [float(r["cycles"]) / 1e6 for r in lag0]
    ax2.plot(x, c2, "o-", color="#7c3aed", lw=2.3, ms=6.5, label="mode 2 (周期 7)")
    ax2.plot(x, c0, "^--", color="#059669", lw=2.0, ms=6, label="mode 0 (随机对照)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(w) for w in ws])
    ax2.set_xlabel("发射宽度 (width)")
    ax2.set_ylabel("执行周期数 (百万 cycles)")
    ax2.set_title("(b) width 2->4 加宽反而变慢的倒挂现象")
    ax2.set_ylim(1.6, 4.15)
    ax2.legend(loc="upper right", fontsize=8.0)
    for xi, v in zip(x, c2):
        off = (0, -14) if xi == 1 else (0, 8)
        ax2.annotate(f"{v:.2f}M", (xi, v), textcoords="offset points", xytext=off,
                     ha="center", fontsize=7.3, color="#5b21b6")
    ax2.annotate("最快档 width=2\n2.751M cycles", (1, c2[1]), xytext=(1.35, 3.48),
                 arrowprops=dict(arrowstyle="->", color="#5b21b6"), fontsize=7.6, color="#5b21b6", fontweight="bold")

    # Panel C: Task 5 width x bp squashed_insts & speedup on mode 0
    ax3 = axes[2]
    w5 = [1, 2, 4, 8]
    loc_rows = [r for r in wxbp if r["bp"] == "local"]
    tag_rows = [r for r in wxbp if r["bp"] == "tage"]
    sq_loc = [float(r["squashed_insts"]) / 1e6 for r in loc_rows]
    sq_tag = [float(r["squashed_insts"]) / 1e6 for r in tag_rows]
    sp_loc = [float(loc_rows[0]["cycles"]) / float(r["cycles"]) for r in loc_rows]
    sp_tag = [float(tag_rows[0]["cycles"]) / float(r["cycles"]) for r in tag_rows]

    x5 = np.arange(len(w5))
    wbar = 0.35
    ax3.bar(x5 - wbar / 2, sq_loc, wbar, color="#f97316", alpha=0.82, label="local 被冲刷指令 (M)")
    ax3.bar(x5 + wbar / 2, sq_tag, wbar, color="#0ea5e9", alpha=0.82, label="tage 被冲刷指令 (M)")
    ax3.set_xticks(x5)
    ax3.set_xticklabels([f"w={w}" for w in w5])
    ax3.set_ylabel("被冲刷指令数 (百万条)")
    ax3.set_title("(c) 宽度 × 预测器: 冲刷代价与加速比")
    ax3.set_ylim(0, 5.1)
    ax3_r = ax3.twinx()
    ax3_r.grid(False)
    ax3_r.plot(x5, sp_loc, "o-", color="#c2410c", lw=2.0, label="local 自身加速比")
    ax3_r.plot(x5, sp_tag, "s-", color="#0369a1", lw=2.0, label="tage 自身加速比")
    ax3_r.set_ylabel("相对 width=1 加速比 (×)")
    ax3_r.set_ylim(0.8, 3.0)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(IMG / "fig4_task4_lag_and_wxbp.png")
    plt.close(fig)


def fig5_btb_allin_timing():
    btb_rows = load_csv("lab4_btb")
    w_rows = load_csv("lab4_width")
    allin = load_csv("lab4_allin")[0]
    t_rows = load_csv("lab4_l3timing")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: BTB knee
    ax1 = axes[0]
    entries = [r["btb-entries"] for r in btb_rows]
    xb = np.arange(len(entries))
    m_pred = [float(r["bp_miss_predictor"]) for r in btb_rows]
    m_btb = [float(r["bp_miss_btb"]) for r in btb_rows]
    ax1.bar(xb, m_pred, width=0.52, color="#3b82f6", label="方向预测错误 (bp_miss_predictor)")
    ax1.bar(xb, m_btb, width=0.52, bottom=m_pred, color="#ef4444", label="BTB 缺失错误 (bp_miss_btb)")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(entries)
    ax1.set_xlabel("BTB 表项数 (btb-entries)")
    ax1.set_ylabel("总误预测次数 (bp_mispredicts)")
    ax1.set_title("(a) BTB 容量拐点与独立性验证 (qnn)")
    ax1.set_ylim(0, 3450)
    ax1.legend(loc="upper right", fontsize=7.5)
    for xi, mp, mb in zip(xb, m_pred, m_btb):
        ax1.text(xi, mp + mb + 55, f"{int(mp+mb)}\n(BTB:{int(mb)})", ha="center", va="bottom", fontsize=7.2)

    # Panel B: Task 7 baseline vs all-in
    ax2 = axes[1]
    base_cyc = float([r for r in w_rows if r["width"] == "8"][0]["cycles"])
    allin_cyc = float(allin["cycles"])
    labels = ["默认基线\n(--cpu o3)", "综合扩容\n(ROB384/LQ128/IQ128/TAGE-SC-L)"]
    vals = [base_cyc / 1e6, allin_cyc / 1e6]
    bars = ax2.bar([0, 1], vals, width=0.48, color=["#64748b", "#10b981"])
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylabel("执行周期数 (百万 cycles)")
    ax2.set_title("(b) 任务 7 综合扩容收益与饱和验证")
    ax2.set_ylim(0, 1.32)
    ax2.text(0, vals[0] + 0.025, f"{int(base_cyc):,}\nIPC={float([r for r in w_rows if r['width'] == '8'][0]['ipc']):.3f}",
             ha="center", va="bottom", fontsize=7.8)
    ax2.text(1, vals[1] + 0.025, f"{int(allin_cyc):,}\nIPC={float(allin['ipc']):.3f}\n(+{(base_cyc/allin_cyc - 1)*100:.1f}%)",
             ha="center", va="bottom", fontsize=7.8, color="#047857", fontweight="bold")

    # Panel C: Q1 timing CPU vs MSHR misses & cycle spread
    ax3 = axes[2]
    pols = [r["l1d-repl"] for r in t_rows]
    xt = np.arange(len(pols))
    mshr = [float(r["l1d_mshr_misses"]) / 1e3 for r in t_rows]
    tcyc = [float(r["cycles"]) / 1e6 for r in t_rows]
    b3 = ax3.bar(xt, mshr, width=0.52, color="#f59e0b", alpha=0.85, label="L1D MSHR 失效 (千次)")
    ax3.set_xticks(xt)
    ax3.set_xticklabels(pols)
    ax3.set_ylabel("L1D MSHR 失效次数 (千次)", color="#b45309")
    ax3.set_title("(c) 思考题 1: timing 核替换失效 vs 总周期")
    ax3.set_ylim(0, 15.8)
    for xi, mv in zip(xt, mshr):
        ax3.text(xi, mv + 0.3, f"{mv:.2f}K", ha="center", va="bottom", fontsize=7.3, color="#92400e")
    ax3_r = ax3.twinx()
    ax3_r.grid(False)
    ax3_r.plot(xt, tcyc, "o-", color="#1d4ed8", lw=2.2, ms=6, label="总执行周期 (M)")
    ax3_r.set_ylabel("总执行周期 (百万 cycles)", color="#1d4ed8")
    ax3_r.set_ylim(25.0, 27.6)
    for xi, cv in zip(xt, tcyc):
        ax3_r.annotate(f"{cv:.2f}M", (xi, cv), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=7.2, color="#1e40af")

    fig.tight_layout()
    fig.savefig(IMG / "fig5_btb_allin_timing.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_width_queues()
    fig2_iq_control_bottleneck()
    fig3_bp_qnn_vs_branchy()
    fig4_task4_lag_and_wxbp()
    fig5_btb_allin_timing()
    print("Generated all 5 figures successfully in", IMG)
