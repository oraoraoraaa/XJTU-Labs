#!/usr/bin/env python3
"""Generate all 4 publication-quality figures for Lab 6 from raw CSVs."""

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


def fig1_where_pe():
    rows = load_csv("lab6_where_pe")
    l2 = [r for r in rows if r["accel"] == "l2bus"]
    mem = [r for r in rows if r["accel"] == "membus"]
    pes = [8, 16, 32, 64]
    x = np.arange(len(pes))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (a) Theoretical Roofline (raw XBar 32/16) vs Measured macs/cycle
    ax = axes[0]
    I = 813056.0 / 820352.0
    th_l2 = [min(pe, 32.0 * I) for pe in pes]
    th_mem = [min(pe, 16.0 * I) for pe in pes]
    m_l2 = [float(r["accel_macs_per_cycle"]) for r in l2]
    m_mem = [float(r["accel_macs_per_cycle"]) for r in mem]

    ax.plot(x, th_l2, "--", color="#60a5fa", lw=1.8, label="l2bus 理论预测 (Bmax=32)")
    ax.plot(x, m_l2, "o-", color="#1d4ed8", lw=2.3, ms=6.5, label="l2bus 实测吞吐")
    ax.plot(x, th_mem, "--", color="#fb923c", lw=1.8, label="membus 理论预测 (Bmax=16)")
    ax.plot(x, m_mem, "s-", color="#ea580c", lw=2.3, ms=6.5, label="membus 实测吞吐")
    ax.set_xticks(x)
    ax.set_xticklabels([str(p) for p in pes])
    ax.set_xlabel("乘加阵列规模 (--accel-pe)")
    ax.set_ylabel("有效计算吞吐 (MAC/cycle)")
    ax.set_title("(a) 理论峰值预测 vs 实测有效算力")
    ax.set_ylim(0, 38)
    ax.legend(loc="upper left", fontsize=7.6)
    for xi, v1, v2 in zip(x, m_l2, m_mem):
        ax.annotate(f"{v1:.2f}", (xi, v1), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7.5, color="#1d4ed8", fontweight="bold")
        ax.annotate(f"{v2:.2f}", (xi, v2), textcoords="offset points", xytext=(0, -13),
                    ha="center", fontsize=7.5, color="#c2410c", fontweight="bold")

    # (b) Cycles comparison + T_CPU baseline line
    ax2 = axes[1]
    c_l2 = [float(r["cycles"]) / 1e3 for r in l2]
    c_mem = [float(r["cycles"]) / 1e3 for r in mem]
    w = 0.35
    b1 = ax2.bar(x - w / 2, c_l2, w, color="#2563eb", alpha=0.88, label="l2bus 总周期")
    b2 = ax2.bar(x + w / 2, c_mem, w, color="#f97316", alpha=0.88, label="membus 总周期")
    ax2.axhline(57.0, color="#059669", ls=":", lw=1.6, label="未卸载 CPU 部分 (~57K)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"pe={p}" for p in pes])
    ax2.set_ylabel("ROI 总周期数 (千 cycles)")
    ax2.set_title("(b) 挂载点与 PE 对总执行时间的影响")
    ax2.set_ylim(0, 195)
    ax2.legend(loc="upper right", fontsize=7.6)
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, f"{b.get_height():.1f}K",
                 ha="center", va="bottom", fontsize=7.2, color="#1d4ed8")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, f"{b.get_height():.1f}K",
                 ha="center", va="bottom", fontsize=7.2, color="#c2410c")

    # (c) accel_stall_frac regime classification
    ax3 = axes[2]
    s_l2 = [float(r["accel_stall_frac"]) * 100 for r in l2]
    s_mem = [float(r["accel_stall_frac"]) * 100 for r in mem]
    ax3.plot(x, s_l2, "o-", color="#1d4ed8", lw=2.3, ms=6.5, label="l2bus accel_stall_frac")
    ax3.plot(x, s_mem, "s-", color="#ea580c", lw=2.3, ms=6.5, label="membus accel_stall_frac")
    ax3.axhline(5.0, color="#6b7280", ls="--", lw=1.2, label="停顿分界参考 (5%)")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"pe={p}" for p in pes])
    ax3.set_ylabel("乘加停顿周期占比 accel_stall_frac (%)")
    ax3.set_title("(c) 算力受限区与带宽受限区判定")
    ax3.set_ylim(-5, 92)
    ax3.legend(loc="upper left", fontsize=7.8)
    for xi, v1, v2 in zip(x, s_l2, s_mem):
        off1 = (0, -13) if xi == 0 else ((10, -11) if xi == 1 else (0, 8))
        off2 = (0, 8)
        ax3.annotate(f"{v1:.1f}%", (xi, v1), textcoords="offset points", xytext=off1,
                     ha="center", fontsize=7.4, color="#1d4ed8")
        if abs(v2 - v1) > 4:
            ax3.annotate(f"{v2:.1f}%", (xi, v2), textcoords="offset points", xytext=off2,
                         ha="center", fontsize=7.4, color="#c2410c")

    fig.tight_layout()
    fig.savefig(IMG / "fig1_where_pe.png")
    plt.close(fig)


def fig2_little_law():
    rows = load_csv("lab6_out")
    l2 = [r for r in rows if r["accel"] == "l2bus"]
    mem = [r for r in rows if r["accel"] == "membus"]
    ns = [int(r["accel-outstanding"]) for r in l2]
    b_l2 = [float(r["accel_bytes_per_cycle"]) for r in l2]
    b_mem = [float(r["accel_bytes_per_cycle"]) for r in mem]

    L_l2 = 64.0 / b_l2[0]
    L_mem = 64.0 / b_mem[0]
    bmax_l2 = max(b_l2)
    bmax_mem = max(b_mem)
    nstar_l2 = L_l2 * bmax_l2 / 64.0
    nstar_mem = L_mem * bmax_mem / 64.0

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))

    # Left: Required line chart vs log2(N) index
    ax = axes[0]
    x = np.arange(len(ns))
    ax.plot(x, b_l2, "o-", color="#1d4ed8", lw=2.4, ms=7, label=f"l2bus 实测 (L={L_l2:.2f} cyc, N*={nstar_l2:.2f})")
    ax.plot(x, b_mem, "s-", color="#ea580c", lw=2.4, ms=7, label=f"membus 实测 (L={L_mem:.2f} cyc, N*={nstar_mem:.2f})")
    little_l2 = [min(n * 64.0 / L_l2, bmax_l2) for n in ns]
    little_mem = [min(n * 64.0 / L_mem, bmax_mem) for n in ns]
    ax.plot(x, little_l2, "--", color="#93c5fd", lw=1.7, label="l2bus Little 定律折线")
    ax.plot(x, little_mem, "--", color="#fdba74", lw=1.7, label="membus Little 定律折线")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("最大未完成访存请求数 (--accel-outstanding)")
    ax.set_ylabel("加速器有效带宽 (accel_bytes_per_cycle, B/cycle)")
    ax.set_title("(a) 有效带宽随 outstanding 变化与 Little 定律拟合")
    ax.set_ylim(0, 26)
    ax.legend(loc="lower right", fontsize=7.8)
    for xi, v1, v2 in zip(x, b_l2, b_mem):
        ax.annotate(f"{v1:.2f}", (xi, v1), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7.5, color="#1d4ed8", fontweight="bold")
        ax.annotate(f"{v2:.2f}", (xi, v2), textcoords="offset points", xytext=(0, -13),
                    ha="center", fontsize=7.5, color="#c2410c", fontweight="bold")

    # Right: Linear N zoomed 1..16 showing N* intersection explicitly
    ax2 = axes[1]
    n_cont = np.linspace(0, 10, 200)
    ax2.plot(n_cont, np.minimum(n_cont * 64.0 / L_l2, bmax_l2), "--", color="#60a5fa", lw=1.8, label="l2bus 理想折线 (N*=3.73)")
    ax2.plot(n_cont, np.minimum(n_cont * 64.0 / L_mem, bmax_mem), "--", color="#fb923c", lw=1.8, label="membus 理想折线 (N*=4.14)")
    ns_sub = [1, 2, 4, 8]
    ax2.plot(ns_sub, b_l2[:4], "o-", color="#1d4ed8", lw=2.2, ms=6.5, label="l2bus 实测点")
    ax2.plot(ns_sub, b_mem[:4], "s-", color="#ea580c", lw=2.2, ms=6.5, label="membus 实测点")
    ax2.axvline(nstar_l2, color="#1d4ed8", ls=":", lw=1.2)
    ax2.axvline(nstar_mem, color="#ea580c", ls=":", lw=1.2)
    ax2.set_xlim(0.5, 9.0)
    ax2.set_ylim(0, 25)
    ax2.set_xlabel("线性请求深度 N (--accel-outstanding)")
    ax2.set_ylabel("有效带宽 (B/cycle)")
    ax2.set_title("(b) 排队瞬态导致实测饱和晚于理论拐点 N*")
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.annotate("理论 N*=3.73\n实测在 N=8 完全饱和", (nstar_l2, bmax_l2), xytext=(4.3, 22.8),
                 arrowprops=dict(arrowstyle="->", color="#1d4ed8"), fontsize=7.6, color="#1d4ed8")
    ax2.annotate("N=4: 19.02 vs 22.75\n(误差 +19.6%)", (4, b_l2[2]), xytext=(4.8, 16.0),
                 arrowprops=dict(arrowstyle="->", color="#1e40af"), fontsize=7.4, color="#1e40af")

    fig.tight_layout()
    fig.savefig(IMG / "fig2_little_law.png")
    plt.close(fig)


def fig3_roofline_batch():
    rows = load_csv("lab6_batch")
    l2 = [r for r in rows if r["accel"] == "l2bus"]
    mem = [r for r in rows if r["accel"] == "membus"]

    bmax_l2 = 21.191
    bmax_mem = 12.710
    pe_max = 32.0

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Left: Required Roofline Plot
    ax = axes[0]
    I_grid = np.linspace(0.2, 8.5, 400)
    roof_l2 = np.minimum(pe_max, bmax_l2 * I_grid)
    roof_mem = np.minimum(pe_max, bmax_mem * I_grid)

    ax.plot(I_grid, roof_l2, "-", color="#1d4ed8", lw=2.3, label=f"l2bus 上界: min(32, {bmax_l2:.2f}×I)")
    ax.plot(I_grid, roof_mem, "-", color="#ea580c", lw=2.3, label=f"membus 上界: min(32, {bmax_mem:.2f}×I)")
    ax.axhline(pe_max, color="#374151", ls="--", lw=1.4, label="水平算力上限 (pe = 32 MAC/cycle)")

    I_star_l2 = pe_max / bmax_l2
    I_star_mem = pe_max / bmax_mem
    ax.axvline(I_star_l2, color="#93c5fd", ls=":", lw=1.2)
    ax.axvline(I_star_mem, color="#fdba74", ls=":", lw=1.2)

    batches = [1, 2, 4, 8]
    Il2 = [float(r["accel_macs_per_byte"]) for r in l2]
    Pl2 = [float(r["accel_macs_per_cycle"]) for r in l2]
    Imem = [float(r["accel_macs_per_byte"]) for r in mem]
    Pmem = [float(r["accel_macs_per_cycle"]) for r in mem]

    ax.scatter(Il2, Pl2, s=68, c="#1d4ed8", marker="o", zorder=5, label="l2bus 实测点 (b=1,2,4,8)")
    ax.scatter(Imem, Pmem, s=68, c="#ea580c", marker="s", zorder=5, label="membus 实测点 (b=1,2,4,8)")

    for b, ix, py in zip(batches, Il2, Pl2):
        off = (-8, 10) if b in (2, 4, 8) else (-12, 10)
        ax.annotate(f"b={b}\n({py:.1f})", (ix, py), textcoords="offset points", xytext=off,
                    ha="center", fontsize=7.4, color="#1d4ed8", fontweight="bold")
    for b, ix, py in zip(batches, Imem, Pmem):
        off = (18, -16) if b in (1, 2) else (0, -18)
        ax.annotate(f"b={b} ({py:.1f})", (ix, py), textcoords="offset points", xytext=off,
                    ha="center", fontsize=7.4, color="#c2410c", fontweight="bold")

    ax.annotate(f"I*_l2={I_star_l2:.2f}", (I_star_l2, 4.0), xytext=(I_star_l2 - 0.12, 3.0),
                ha="right", fontsize=7.5, color="#1d4ed8")
    ax.annotate(f"I*_mem={I_star_mem:.2f}", (I_star_mem, 4.0), xytext=(I_star_mem + 0.15, 3.0),
                ha="left", fontsize=7.5, color="#c2410c")

    ax.set_xlim(0.2, 8.3)
    ax.set_ylim(0, 38.5)
    ax.set_xlabel("算术强度 I = accel_macs_per_byte (MAC/Byte)")
    ax.set_ylabel("有效计算吞吐 P = accel_macs_per_cycle (MAC/cycle)")
    ax.set_title("(a) 任务 5 Roofline 模型与 8 实测点验证 (pe=32)")
    ax.legend(loc="lower right", fontsize=7.4)

    # Right: Stacked execution time breakdown (T_accel + T_CPU) across batch 1..8
    ax2 = axes[1]
    x = np.arange(len(batches))
    w = 0.35
    ta_l2 = [float(r["accel_job_cycles"]) / 1e3 for r in l2]
    tc_l2 = [(float(r["cycles"]) - float(r["accel_job_cycles"])) / 1e3 for r in l2]
    ta_mem = [float(r["accel_job_cycles"]) / 1e3 for r in mem]
    tc_mem = [(float(r["cycles"]) - float(r["accel_job_cycles"])) / 1e3 for r in mem]

    ax2.bar(x - w / 2, ta_l2, w, color="#2563eb", label="T_accel (l2bus)")
    ax2.bar(x - w / 2, tc_l2, w, bottom=ta_l2, color="#93c5fd", label="T_CPU (l2bus)")
    ax2.bar(x + w / 2, ta_mem, w, color="#ea580c", label="T_accel (membus)")
    ax2.bar(x + w / 2, tc_mem, w, bottom=ta_mem, color="#fdba74", label="T_CPU (membus)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"batch={b}" for b in batches])
    ax2.set_ylabel("ROI 执行周期数 (千 cycles)")
    ax2.set_title("(b) batch 1->8 非单调变化: 加速器 vs CPU 时间拆分")
    ax2.set_ylim(0, 145)
    ax2.legend(loc="upper right", fontsize=7.3, ncol=2)
    for xi, a1, c1, a2, c2 in zip(x, ta_l2, tc_l2, ta_mem, tc_mem):
        ax2.text(xi - w / 2, a1 + c1 + 1.8, f"{a1+c1:.1f}K", ha="center", va="bottom",
                 fontsize=7.3, color="#1d4ed8", fontweight="bold")
        ax2.text(xi + w / 2, a2 + c2 + 1.8, f"{a2+c2:.1f}K", ha="center", va="bottom",
                 fontsize=7.3, color="#c2410c")
    ax2.annotate("最优点: l2bus, b=2\n83,937 cyc\n(T_CPU占69.2%)", (1 - w / 2, 84.0),
                 xytext=(1.35, 108), arrowprops=dict(arrowstyle="->", color="#1d4ed8"),
                 fontsize=7.6, color="#1d4ed8", fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG / "fig3_roofline_batch.png")
    plt.close(fig)


def fig4_l2_inversion():
    rows = load_csv("lab6_l2")
    l2 = [r for r in rows if r["accel"] == "l2bus"]
    mem = [r for r in rows if r["accel"] == "membus"]
    sizes = [r["l2-size"] for r in l2]
    x = np.arange(len(sizes))

    c_l2 = [float(r["cycles"]) / 1e3 for r in l2]
    c_mem = [float(r["cycles"]) / 1e3 for r in mem]
    ta_l2 = [float(r["accel_job_cycles"]) / 1e3 for r in l2]
    ta_mem = [float(r["accel_job_cycles"]) / 1e3 for r in mem]
    tc_l2 = [(float(r["cycles"]) - float(r["accel_job_cycles"])) / 1e3 for r in l2]
    tc_mem = [(float(r["cycles"]) - float(r["accel_job_cycles"])) / 1e3 for r in mem]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))

    ax = axes[0]
    ax.plot(x, c_l2, "o-", color="#1d4ed8", lw=2.4, ms=7, label="l2bus 总周期")
    ax.plot(x, c_mem, "s-", color="#ea580c", lw=2.4, ms=7, label="membus 总周期")
    ax.axvspan(1.0, 2.0, color="#fef3c7", alpha=0.55, label="反转区间 (64kB--128kB, 跨99KB工作集)")
    ax.set_xticks(x)
    ax.set_xticklabels(sizes)
    ax.set_xlabel("L2 Cache 容量 (--l2-size)")
    ax.set_ylabel("ROI 总周期数 (千 cycles)")
    ax.set_title("(a) L2 容量不足导致挂载点性能反转")
    ax.set_ylim(75, 232)
    ax.legend(loc="upper right", fontsize=7.6)
    for xi, v1, v2 in zip(x, c_l2, c_mem):
        o1 = (0, 8) if xi < 2 else (0, -14)
        o2 = (0, -14) if xi < 2 else (0, 8)
        ax.annotate(f"{v1:.1f}K", (xi, v1), textcoords="offset points", xytext=o1,
                    ha="center", fontsize=7.5, color="#1d4ed8", fontweight="bold")
        ax.annotate(f"{v2:.1f}K", (xi, v2), textcoords="offset points", xytext=o2,
                    ha="center", fontsize=7.5, color="#c2410c", fontweight="bold")

    ax2 = axes[1]
    ax2.plot(x, ta_l2, "o-", color="#1d4ed8", lw=2.2, ms=6.5, label="T_accel (l2bus)")
    ax2.plot(x, ta_mem, "s-", color="#ea580c", lw=2.2, ms=6.5, label="T_accel (membus)")
    ax2.plot(x, tc_l2, "^--", color="#059669", lw=2.0, ms=6.5, label="T_CPU (l2bus)")
    ax2.plot(x, tc_mem, "v:", color="#6b7280", lw=1.9, ms=6.5, label="T_CPU (membus)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sizes)
    ax2.set_xlabel("L2 Cache 容量 (--l2-size)")
    ax2.set_ylabel("执行周期数 (千 cycles)")
    ax2.set_title("(b) 拆分检验: 真正变慢的是 T_accel 而非 T_CPU")
    ax2.set_ylim(20, 175)
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.annotate("全部10点 T_CPU 几乎恒定\n(56.9K--57.7K, 极差1.51%)", (2, tc_l2[2]), xytext=(2.45, 78),
                 arrowprops=dict(arrowstyle="->", color="#059669"), fontsize=7.5, color="#047857", fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG / "fig4_l2_inversion.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_where_pe()
    fig2_little_law()
    fig3_roofline_batch()
    fig4_l2_inversion()
    print("Generated all 4 Lab 6 figures in", IMG)
