#!/usr/bin/env python3
"""Generate 5 publication-quality figures for Lab 5 from raw CSVs."""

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


def load(name):
    with open(RES / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


VARIANTS = ["qnn", "qnn_dotp8my", "qnn_dotp8", "qnn_dotp8u4", "qnn_dotp8x2", "qnn_dotp8x4", "qnn_dotp8x4c"]
LABELS = ["qnn\n(基线)", "dotp8my\n(自写)", "dotp8\n(1acc)", "dotp8u4\n(1acc,4x)", "dotp8x2\n(2acc,2x)", "dotp8x4\n(4acc,66B)", "dotp8x4c\n(4acc,60B)"]


def fig1_main_variants():
    rows = [load(f"lab5_{v}")[0] for v in VARIANTS]
    insts_m = [float(r["insts"]) / 1e6 for r in rows]
    cyc_k = [float(r["cycles"]) / 1e3 for r in rows]
    ipc = [float(r["ipc"]) for r in rows]
    speedup = [float(rows[0]["cycles"]) / float(r["cycles"]) for r in rows]
    inst_ratio = [float(rows[0]["insts"]) / float(r["insts"]) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    x = np.arange(len(VARIANTS))

    # (a) insts & cycles
    ax = axes[0]
    w = 0.38
    b1 = ax.bar(x - w / 2, insts_m, w, color="#3b82f6", alpha=0.85, label="指令数 (百万条)")
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=7.5)
    ax.set_ylabel("ROI 动态指令数 (M)", color="#1d4ed8")
    ax.set_title("(a) 7 个版本的指令数缩减对比 (lat=3)")
    ax.set_ylim(0, 6.9)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"{b.get_height():.2f}M",
                ha="center", va="bottom", fontsize=6.8, color="#1e40af")
    ax_r = ax.twinx()
    ax_r.grid(False)
    ax_r.plot(x + w / 2, cyc_k, "o-", color="#dc2626", lw=2.0, ms=6, label="周期数 (千 cycles)")
    ax_r.set_ylabel("执行周期数 (K cycles)", color="#dc2626")
    ax_r.set_ylim(0, 1300)
    for xi, cv in zip(x + w / 2, cyc_k):
        ax_r.annotate(f"{cv:.0f}K", (xi, cv), textcoords="offset points", xytext=(0, 8),
                      ha="center", fontsize=6.8, color="#b91c1c")

    # (b) IPC & Speedup
    ax2 = axes[1]
    b2 = ax2.bar(x, speedup, width=0.52, color="#10b981", alpha=0.85, label="周期加速比 (×)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(LABELS, fontsize=7.5)
    ax2.set_ylabel("相对基线加速比 (×)", color="#047857")
    ax2.set_title("(b) 加速比 vs IPC（指令少不等于高 IPC）")
    ax2.set_ylim(0, 5.4)
    for xi, sp in zip(x, speedup):
        ax2.text(xi, sp + 0.1, f"{sp:.2f}×", ha="center", va="bottom", fontsize=7.3, color="#065f46", fontweight="bold")
    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(x, ipc, "s--", color="#d97706", lw=2.0, ms=6, label="IPC")
    ax2_r.set_ylabel("IPC", color="#b45309")
    ax2_r.set_ylim(0, 6.2)
    for xi, ip in zip(x, ipc):
        off = (0, -13) if xi in (0, 2, 4) else (0, 8)
        ax2_r.annotate(f"{ip:.2f}", (xi, ip), textcoords="offset points", xytext=off,
                       ha="center", fontsize=7.0, color="#92400e")

    # (c) Instruction ratio vs actual Speedup
    ax3 = axes[2]
    ax3.bar(x - w / 2, inst_ratio, w, color="#6366f1", alpha=0.85, label="指令缩减倍数 (旧/新)")
    ax3.bar(x + w / 2, speedup, w, color="#10b981", alpha=0.85, label="实际周期加速比")
    ax3.set_xticks(x)
    ax3.set_xticklabels(LABELS, fontsize=7.5)
    ax3.set_ylabel("倍数 (×)")
    ax3.set_title("(c) 指令比 vs 加速比差额 (依赖链/取指/访存)")
    ax3.set_ylim(0, 12.8)
    ax3.legend(loc="upper left", fontsize=7.8)
    for xi, ir, sp in zip(x, inst_ratio, speedup):
        ax3.text(xi - w / 2, ir + 0.18, f"{ir:.1f}×", ha="center", va="bottom", fontsize=6.7, color="#4338ca")
        ax3.text(xi + w / 2, sp + 0.18, f"{sp:.2f}×", ha="center", va="bottom", fontsize=6.7, color="#047857")

    fig.tight_layout()
    fig.savefig(IMG / "fig1_main_variants.png")
    plt.close(fig)


def fig2_dep_and_lat_sweep():
    u4 = load("lab5_qnn_dotp8u4")[0]
    x4 = load("lab5_qnn_dotp8x4")[0]
    lats = {}
    for v in ["qnn_dotp8", "qnn_dotp8x2", "qnn_dotp8x4c"]:
        lats[v] = load(f"lab5_lat_{v}")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # (a) u4 vs x4 dependency chain contrast
    ax1 = axes[0]
    cats = ["qnn_dotp8u4\n(1 累加器, 66B)", "qnn_dotp8x4\n(4 累加器, 66B)"]
    cycs = [float(u4["cycles"]) / 1e3, float(x4["cycles"]) / 1e3]
    insts = [float(u4["insts"]) / 1e3, float(x4["insts"]) / 1e3]
    x = np.arange(2)
    w = 0.35
    ax1.bar(x - w / 2, cycs, w, color="#ef4444", alpha=0.85, label="周期数 (K cycles)")
    ax1.bar(x + w / 2, insts, w, color="#3b82f6", alpha=0.85, label="指令数 (K insts)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylabel("数值 (千)")
    ax1.set_title("(a) 唯一变量=累加器数: u4 指令少却更慢")
    ax1.set_ylim(0, 680)
    ax1.legend(loc="upper right", fontsize=7.8)
    for xi, c, i in zip(x, cycs, insts):
        ax1.text(xi - w / 2, c + 10, f"{c:.1f}K", ha="center", fontsize=7.5, color="#b91c1c", fontweight="bold")
        ax1.text(xi + w / 2, i + 10, f"{i:.1f}K", ha="center", fontsize=7.5, color="#1d4ed8")

    # (b) Latency sweep
    ax2 = axes[1]
    lat_x = [int(r["dotp8-lat"]) for r in lats["qnn_dotp8"]]
    c_p8 = [float(r["cycles"]) / 1e3 for r in lats["qnn_dotp8"]]
    c_x2 = [float(r["cycles"]) / 1e3 for r in lats["qnn_dotp8x2"]]
    c_x4c = [float(r["cycles"]) / 1e3 for r in lats["qnn_dotp8x4c"]]
    ax2.plot(lat_x, c_p8, "o-", color="#dc2626", lw=2.3, ms=6.5, label="qnn_dotp8 (1 acc)")
    ax2.plot(lat_x, c_x2, "s-", color="#f59e0b", lw=2.2, ms=6, label="qnn_dotp8x2 (2 acc)")
    ax2.plot(lat_x, c_x4c, "^-", color="#10b981", lw=2.3, ms=6.5, label="qnn_dotp8x4c (4 acc)")
    ax2.axvline(3, color="#6b7280", ls=":", lw=1.2)
    ax2.set_xticks(lat_x)
    ax2.set_xlabel("dotp8 执行延迟 (dotp8-lat 周期)")
    ax2.set_ylabel("执行周期数 (千 cycles)")
    ax2.set_title("(b) 执行延迟敏感度曲线 (lat=1..8)")
    ax2.set_ylim(180, 960)
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.annotate(f"lat=8: {c_p8[-1]:.0f}K\n({c_p8[-1]/c_p8[0]:.2f}×)", (8, c_p8[-1]),
                 xytext=(5.8, 860), arrowprops=dict(arrowstyle="->", color="#dc2626"), fontsize=7.5, color="#b91c1c")
    ax2.annotate(f"x4c@lat8: {c_x4c[-1]:.0f}K\n({c_x4c[-1]/c_x4c[0]:.2f}×)", (8, c_x4c[-1]),
                 xytext=(5.2, 195), arrowprops=dict(arrowstyle="->", color="#059669"), fontsize=7.5, color="#047857")

    # (c) lat=1 closeup showing frontend/x2 inversion + sensitivity bar
    ax3 = axes[2]
    vers = ["qnn_dotp8", "qnn_dotp8x2", "qnn_dotp8x4c"]
    sens = [float(lats[v][-1]["cycles"]) / float(lats[v][0]["cycles"]) for v in vers]
    lat1_k = [float(lats[v][0]["cycles"]) / 1e3 for v in vers]
    x3 = np.arange(3)
    b3 = ax3.bar(x3, sens, width=0.45, color=["#dc2626", "#f59e0b", "#10b981"], alpha=0.85, label="延迟敏感度 (lat8/lat1)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["dotp8\n(1 acc)", "dotp8x2\n(2 acc)", "dotp8x4c\n(4 acc)"], fontsize=8.2)
    ax3.set_ylabel("延迟敏感度 (lat=8 ÷ lat=1)", color="#374151")
    ax3.set_title("(c) 延迟敏感度 vs lat=1 周期 (x2 略慢于单链)")
    ax3.set_ylim(0, 4.2)
    for b, sv in zip(b3, sens):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{sv:.2f}×",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3_r = ax3.twinx()
    ax3_r.grid(False)
    ax3_r.plot(x3, lat1_k, "D--", color="#2563eb", lw=2.0, ms=6, label="lat=1 周期数 (K)")
    ax3_r.set_ylabel("lat=1 执行周期数 (K)", color="#1d4ed8")
    ax3_r.set_ylim(220, 268)
    for xi, lv in zip(x3, lat1_k):
        off = (0, -13) if xi == 0 else (0, 9)
        ax3_r.annotate(f"{lv:.1f}K", (xi, lv), textcoords="offset points", xytext=off,
                       ha="center", fontsize=7.5, color="#1d4ed8", fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

    fig.tight_layout()
    fig.savefig(IMG / "fig2_dep_and_lat_sweep.png")
    plt.close(fig)


def fig3_fetch_boundary_64B():
    x4 = load("lab5_qnn_dotp8x4")[0]
    x4c = load("lab5_qnn_dotp8x4c")[0]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    cats = ["qnn_dotp8x4\n(66 B 跨界)", "qnn_dotp8x4c\n(60 B 整块)"]
    x = np.arange(2)

    # (a) insts vs cycles reduction %
    ax1 = axes[0]
    w = 0.36
    inst_norm = [100.0, float(x4c["insts"]) / float(x4["insts"]) * 100.0]
    cyc_norm = [100.0, float(x4c["cycles"]) / float(x4["cycles"]) * 100.0]
    ax1.bar(x - w / 2, inst_norm, w, color="#6366f1", label="指令数归一化 (%)")
    ax1.bar(x + w / 2, cyc_norm, w, color="#10b981", label="周期数归一化 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylabel("相对 x4 比例 (%)")
    ax1.set_title("(a) -9.80% 指令却换来 -16.20% 周期缩减")
    ax1.set_ylim(0, 118)
    ax1.legend(loc="lower right", fontsize=7.8)
    ax1.text(0 - w / 2, 102, f"{int(float(x4['insts'])):,}", ha="center", fontsize=7.2)
    ax1.text(1 - w / 2, inst_norm[1] + 2, f"{int(float(x4c['insts'])):,}\n(-9.80%)", ha="center", fontsize=7.2, color="#4338ca")
    ax1.text(0 + w / 2, 102, f"{int(float(x4['cycles'])):,}", ha="center", fontsize=7.2)
    ax1.text(1 + w / 2, cyc_norm[1] + 2, f"{int(float(x4c['cycles'])):,}\n(-16.20%)", ha="center", fontsize=7.2, color="#047857", fontweight="bold")

    # (b) fetch_cache_lines & icache_stall_cycles
    ax2 = axes[1]
    fl = [float(x4["fetch_cache_lines"]) / 1e3, float(x4c["fetch_cache_lines"]) / 1e3]
    ic = [float(x4["icache_stall_cycles"]) / 1e3, float(x4c["icache_stall_cycles"]) / 1e3]
    ax2.bar(x - w / 2, fl, w, color="#f97316", label="取指块次数 (K)")
    ax2.bar(x + w / 2, ic, w, color="#ef4444", label="取指停顿周期 (K)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("次数 / 周期 (千)")
    ax2.set_title("(b) 跨越 64 B 取指块边界的 8.88× 惩罚")
    ax2.set_ylim(0, 145)
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.text(0 - w / 2, fl[0] + 2, f"{fl[0]:.1f}K", ha="center", fontsize=7.5)
    ax2.text(1 - w / 2, fl[1] + 2, f"{fl[1]:.2f}K\n(↓8.88×)", ha="center", fontsize=7.3, color="#c2410c", fontweight="bold")
    ax2.text(0 + w / 2, ic[0] + 2, f"{ic[0]:.1f}K", ha="center", fontsize=7.5)
    ax2.text(1 + w / 2, ic[1] + 2, f"{ic[1]:.2f}K\n(↓8.62×)", ha="center", fontsize=7.3, color="#b91c1c", fontweight="bold")

    # (c) Bottleneck transfer: lq_full_events
    ax3 = axes[2]
    lq = [float(x4["lq_full_events"]) / 1e3, float(x4c["lq_full_events"]) / 1e3]
    iq = [float(x4["iq_full_events"]) / 1e3, float(x4c["iq_full_events"]) / 1e3]
    ax3.bar(x - w / 2, iq, w, color="#3b82f6", label="IQFullEvents (K)")
    ax3.bar(x + w / 2, lq, w, color="#8b5cf6", label="LQFullEvents (K)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, fontsize=8.5)
    ax3.set_ylabel("队列满阻塞次数 (千次)")
    ax3.set_title("(c) 解除取指瓶颈后，LQ 满阻塞暴露出来")
    ax3.set_ylim(0, 102)
    ax3.legend(loc="upper left", fontsize=7.8)
    ax3.text(0 - w / 2, iq[0] + 1.5, f"{iq[0]:.1f}K", ha="center", fontsize=7.5)
    ax3.text(1 - w / 2, iq[1] + 1.5, f"{iq[1]:.1f}K", ha="center", fontsize=7.5)
    ax3.text(0 + w / 2, lq[0] + 1.5, f"{int(float(x4['lq_full_events']))}", ha="center", fontsize=7.5, color="#5b21b6")
    ax3.text(1 + w / 2, lq[1] + 1.5, f"{lq[1]:.1f}K!", ha="center", fontsize=7.8, color="#5b21b6", fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG / "fig3_fetch_boundary_64B.png")
    plt.close(fig)


def fig4_codesign_and_traffic():
    rows = [load(f"lab5_{v}")[0] for v in VARIANTS]
    base_cyc = float(rows[0]["cycles"])
    lats = {v: {int(r["dotp8-lat"]): float(r["cycles"]) for r in load(f"lab5_lat_{v}")}
            for v in ["qnn_dotp8", "qnn_dotp8x2", "qnn_dotp8x4c"]}

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # (a) Task 7 co-design lat=1,3,6 speedups
    ax1 = axes[0]
    vers = ["qnn_dotp8", "qnn_dotp8x2", "qnn_dotp8x4c"]
    vnames = ["1 累加器 (qnn_dotp8)", "2 累加器 (qnn_dotp8x2)", "4 累加器紧凑 (qnn_dotp8x4c)"]
    x = np.arange(3)
    w = 0.25
    for idx, lat in enumerate([1, 3, 6]):
        sp = [base_cyc / lats[v][lat] for v in vers]
        bars = ax1.bar(x + (idx - 1) * w, sp, w,
                       color=["#93c5fd", "#2563eb", "#1e3a8a"][idx],
                       label=f"dotp8-lat = {lat}")
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}×",
                     ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vnames, fontsize=8.5)
    ax1.set_ylabel("相对基线 qnn 加速比 (×)")
    ax1.set_title("(a) 任务 7 软硬件协同：多累加器可容忍高延迟硬件")
    ax1.set_ylim(0, 5.75)
    ax1.legend(loc="upper center", ncol=3, fontsize=8.0)

    # (b) l1d_mshr_misses vs l1d_misses across all 7 variants
    ax2 = axes[1]
    xv = np.arange(len(VARIANTS))
    mshr_k = [float(r["l1d_mshr_misses"]) / 1e3 for r in rows]
    miss_k = [float(r["l1d_misses"]) / 1e3 for r in rows]
    w2 = 0.38
    ax2.bar(xv - w2 / 2, miss_k, w2, color="#94a3b8", label="l1d_misses (千次，次级失效)")
    ax2.bar(xv + w2 / 2, mshr_k, w2, color="#ef4444", label="l1d_mshr_misses (千次，真实 L2 流量)")
    ax2.set_xticks(xv)
    ax2.set_xticklabels(LABELS, fontsize=7.5)
    ax2.set_ylabel("L1D 失效次数 (千次)")
    ax2.set_title("(b) 访存墙铁证：全部版本发往 L2 的 MSHR 流量恒定 (~12.83K)")
    ax2.set_ylim(0, 235)
    ax2.legend(loc="upper right", fontsize=8.0)
    for xi, ms, mh in zip(xv, miss_k, mshr_k):
        ax2.text(xi - w2 / 2, ms + 3, f"{ms:.1f}K", ha="center", fontsize=6.8, color="#475569")
        ax2.text(xi + w2 / 2, mh + 3, f"{mh:.2f}K", ha="center", fontsize=6.8, color="#b91c1c", fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG / "fig4_codesign_and_traffic.png")
    plt.close(fig)


def fig5_lab4_q6_verify():
    q = load("lab5_qnn")[0]
    d = load("lab5_qnn_dotp8")[0]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    cats = ["qnn\n(标量基线)", "qnn_dotp8\n(单累加器)"]
    x = np.arange(2)

    # (a) iq_full_events
    ax1 = axes[0]
    iq = [float(q["iq_full_events"]) / 1e3, float(d["iq_full_events"]) / 1e3]
    b1 = ax1.bar(x, iq, width=0.45, color=["#64748b", "#10b981"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylabel("IQFullEvents (千次)")
    ax1.set_title("(a) 思考题 1：iq_full_events 显著下降 (-50.1%)")
    ax1.set_ylim(0, 82)
    for xi, v in zip(x, iq):
        ax1.text(xi, v + 1.5, f"{int(v*1000):,}", ha="center", fontsize=8.0, fontweight="bold")

    # (b) l1d_mlp decomposition
    ax2 = axes[1]
    mlp = [float(q["l1d_mlp"]), float(d["l1d_mlp"])]
    m_num = [float(q["l1d_misses"]) / 1e3, float(d["l1d_misses"]) / 1e3]
    m_den = [float(q["l1d_mshr_misses"]) / 1e3, float(d["l1d_mshr_misses"]) / 1e3]
    w = 0.34
    ax2.bar(x - w / 2, m_num, w, color="#94a3b8", label="分子 l1d_misses (K)")
    ax2.bar(x + w / 2, m_den, w, color="#ef4444", label="分母 l1d_mshr_misses (K)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("L1D 失效统计 (千次)")
    ax2.set_title("(b) l1d_mlp 下降源自次级 lb 归并为 ld (非并行度恶化)")
    ax2.set_ylim(0, 240)
    ax2.legend(loc="upper right", fontsize=7.5)
    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(x, mlp, "o-", color="#7c3aed", lw=2.3, ms=7, label="l1d_mlp")
    ax2_r.set_ylabel("l1d_mlp", color="#6d28d9")
    ax2_r.set_ylim(0, 19)
    for xi, mv in zip(x, mlp):
        ax2_r.annotate(f"MLP={mv:.2f}", (xi, mv), textcoords="offset points", xytext=(0, 9),
                       ha="center", fontsize=8.0, color="#5b21b6", fontweight="bold")

    # (c) squash_ratio decomposition
    ax3 = axes[2]
    bpm = [float(q["bp_mispredicts"]), float(d["bp_mispredicts"])]
    sq_r = [float(q["squash_ratio"]) * 100, float(d["squash_ratio"]) * 100]
    b3 = ax3.bar(x, bpm, width=0.45, color=["#60a5fa", "#3b82f6"], label="bp_mispredicts (几乎恒定)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, fontsize=8.5)
    ax3.set_ylabel("分支误预测次数 (bp_mispredicts)", color="#1d4ed8")
    ax3.set_title("(c) squash_ratio 上升 6.08× 源自分母 insts 缩减 7.06×")
    ax3.set_ylim(0, 1950)
    for xi, v in zip(x, bpm):
        ax3.text(xi, v - 140, f"mis={int(v)}", ha="center", fontsize=8.0, color="white", fontweight="bold")
    ax3_r = ax3.twinx()
    ax3_r.grid(False)
    ax3_r.plot(x, sq_r, "s-", color="#dc2626", lw=2.3, ms=7, label="squash_ratio (%)")
    ax3_r.set_ylabel("squash_ratio (%)", color="#dc2626")
    ax3_r.set_ylim(0, 6.2)
    for xi, sv in zip(x, sq_r):
        ax3_r.annotate(f"squash_ratio={sv:.2f}%", (xi, sv), textcoords="offset points", xytext=(0, 10),
                       ha="center", fontsize=7.8, color="#b91c1c", fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG / "fig5_lab4_q6_verify.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_main_variants()
    fig2_dep_and_lat_sweep()
    fig3_fetch_boundary_64B()
    fig4_codesign_and_traffic()
    fig5_lab4_q6_verify()
    print("Generated all 5 Lab 5 figures cleanly in", IMG)
