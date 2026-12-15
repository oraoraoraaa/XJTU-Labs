#!/usr/bin/env python3
"""Generate Lab 7 Pareto frontier and area breakdown / sensitivity plots."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def read_csv(path):
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            name = r["outdir"]
            d = {k: float(v) if k != "outdir" else v for k, v in r.items()}
            rows[name] = d
    return rows

base_rows = read_csv("results/lab7_mine.csv")
sens05 = read_csv("results/lab7_sens_0.5x.csv")
sens20 = read_csv("results/lab7_sens_2.0x.csv")

# Route classification
routes = {
    "base": ("Pure SW / 基线", "#64748b", "s"),
    "s02":  ("Pure SW / 基线", "#64748b", "s"),
    "s03":  ("dotp8 自定义指令", "#8b5cf6", "^"),
    "s01":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s04":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s06":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s07":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s08":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s09":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s10":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s14":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s15":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s16":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s17":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s18":  ("Accel + L2 (l2bus)", "#2563eb", "o"),
    "s05":  ("Accel No-L2 (membus)", "#ea580c", "D"),
    "s11":  ("Accel No-L2 (membus)", "#ea580c", "D"),
    "s12":  ("Accel No-L2 (membus)", "#ea580c", "D"),
    "s13":  ("Accel No-L2 (membus)", "#ea580c", "D"),
}

# Compute Pareto frontier over all points
pts = sorted([(d["area"], d["cycles"], k) for k, d in base_rows.items()])
pareto = []
best_t = float("inf")
for a, t, k in pts:
    if t < best_t:
        pareto.append((a, t, k))
        best_t = t

# ---- Figure 1: Pareto Frontier (2-panel: Full overview + Zoomed accel region) ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220)

# Shaded feasible region
for ax in (ax1, ax2):
    ax.axvspan(280, 600, color="#dcfce7", alpha=0.35, zorder=0)
    ax.axvline(600.0, color="#dc2626", linestyle="--", linewidth=1.8, zorder=3, label="面积上限 600 A")
    ax.grid(True, linestyle=":", alpha=0.5, zorder=0)

# Panel (a): Full log-Y overview including base, s02, s03
seen_labels = set()
for k, d in base_rows.items():
    rlabel, col, mk = routes[k]
    lbl = rlabel if rlabel not in seen_labels else None
    seen_labels.add(rlabel)
    ax1.scatter(d["area"], d["cycles"] / 1e3, color=col, marker=mk, s=55 if k != "s16" else 95,
                edgecolor="black" if k in ("s16", "s18", "s05", "base") else "white", linewidth=0.8,
                zorder=5, label=lbl)

pa = [x[0] for x in pareto]
pt = [x[1] / 1e3 for x in pareto]
ax1.plot(pa, pt, color="#0f172a", linestyle="-", linewidth=1.5, alpha=0.75, zorder=4, label="Pareto 前沿")
ax1.set_yscale("log")
ax1.set_xlim(290, 945)
ax1.set_ylim(45, 2600)
ax1.set_xlabel("芯片总面积 A (1 A = 1 KB SRAM)", fontsize=10.5)
ax1.set_ylabel("ROI 执行周期数 T (千 cycles, 对数坐标)", fontsize=10.5)
ax1.set_title("(a) 全局设计空间与三条路线对比 (含 SW / dotp8 / Accel)", fontsize=11, fontweight="bold")

# Annotate key macro anchors in Panel (a)
ann_a = {
    "base": ("base 基线\n(836.0 A, 1102K)", (-105, -28)),
    "s02":  ("s02 Pure SW\n(555.6 A, 1290K)", (-105, 8)),
    "s03":  ("s03 dotp8\n(533.8 A, 240K)", (-95, 10)),
    "s01":  ("s01 Lab6参考\n(900.0 A, 95.6K)", (-105, 18)),
    "s12":  ("s12 (325.7 A, 107K)", (-10, 14)),
    "s05":  ("s05 min-ADP\n(393.9 A, 86.0K)", (-25, -28)),
    "s16":  ("★ s16 性能冠军\n(593.6 A, 70.8K)", (12, -22)),
}
for k, (txt, ofs) in ann_a.items():
    d = base_rows[k]
    ax1.annotate(txt, (d["area"], d["cycles"] / 1e3), xytext=ofs, textcoords="offset points",
                 fontsize=8.0, fontweight="bold" if k == "s16" else "normal",
                 color="#1d4ed8" if k == "s16" else "#0f172a",
                 arrowprops=dict(arrowstyle="-", color="#475569", lw=0.7))
ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.48), fontsize=8.0, framealpha=0.94)

# Panel (b): Zoomed accelerator frontier (A: 310..635, T: 67K..112K)
for k, d in base_rows.items():
    if d["cycles"] > 115000 or d["area"] > 625:
        continue
    rlabel, col, mk = routes[k]
    sz = 120 if k == "s16" else (85 if k in ("s05", "s18", "s12", "s06") else 60)
    ax2.scatter(d["area"], d["cycles"] / 1e3, color=col, marker=mk, s=sz,
                edgecolor="black" if k in ("s16", "s18", "s05", "s12", "s06") else "white", linewidth=0.9, zorder=5)

pa_z = [x[0] for x in pareto if x[0] <= 625 and x[1] <= 115000]
pt_z = [x[1] / 1e3 for x in pareto if x[0] <= 625 and x[1] <= 115000]
ax2.plot(pa_z, pt_z, color="#0f172a", linestyle="-", linewidth=1.6, alpha=0.8, zorder=4)
ax2.set_xlim(310, 646)
ax2.set_ylim(66.5, 112)
ax2.set_xlabel("芯片总面积 A (1 A = 1 KB SRAM)", fontsize=10.5)
ax2.set_ylabel("ROI 执行周期数 T (千 cycles)", fontsize=10.5)
ax2.set_title("(b) 加速器配置局部放大 (预算线左侧 600 A 可行域)", fontsize=11, fontweight="bold")

# Use explicit data coordinates for clean zero-overlap layout
ann_b_xy = {
    "s12": ("s12 (325.7A, 107.1K)", (338, 107.0)),
    "s05": ("s05 最小ADP (393.9A, 86.0K)", (322, 81.2)),
    "s13": ("s13 (425.9A, 99.6K)", (436, 99.4)),
    "s04": ("s04 (477.3A, 88.0K)", (438, 90.8)),
    "s11": ("s11 (532.0A, 84.1K)", (538, 84.3)),
    "s08": ("s08 (558.9A, 81.4K)", (466, 81.8)),
    "s10": ("s10 (601.0A, 超预算)", (548, 88.8)),
    "s06": ("s06 (541.3A, 75.1K)", (362, 77.6)),
    "s07": ("s07 (573.3A, 76.0K)", (546, 78.4)),
    "s18": ("s18 最小EDP (589.0A, 73.7K)", (428, 76.2)),
    "s09": ("s09 (590.9A, 73.1K)", (446, 73.7)),
    "s17": ("s17 (592.8A, 72.9K)", (446, 71.5)),
    "s16": ("★ s16 性能冠军 (593.6A, 70.8K, 15.56×)", (405, 68.3)),
}
for k, (txt, xypos) in ann_b_xy.items():
    d = base_rows[k]
    ax2.annotate(txt, (d["area"], d["cycles"] / 1e3), xytext=xypos, textcoords="data",
                 fontsize=7.5, fontweight="bold" if k in ("s16", "s18", "s05") else "normal",
                 color="#b91c1c" if k == "s10" else ("#1d4ed8" if k == "s16" else "#0f172a"),
                 arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.6))

ax2.text(605, 106.5, "超预算区\nA > 600 A", color="#dc2626", fontsize=8.0, fontweight="bold")
plt.tight_layout()
plt.savefig("lab-report/images/fig1_pareto.png", dpi=220)
plt.close()

# ---- Figure 2: Area Breakdown & Sensitivity Analysis (accel_mac = 0.5x / 1.0x / 2.0x) ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=220)

cfgs = ["base", "s01", "s03", "s16", "s18", "s05"]
labels = ["base\n(纯SW基线)", "s01\n(Lab6参考)", "s03\n(dotp8)", "s16\n(★性能冠军)", "s18\n(EDP冠军)", "s05\n(No-L2/ADP)"]
comps = [
    ("area_core", "核心 Core", "#3b82f6"),
    ("area_l1i",  "L1I", "#93c5fd"),
    ("area_l1d",  "L1D", "#60a5fa"),
    ("area_l2",   "L2 Cache", "#f59e0b"),
    ("area_dotp8","dotp8 FU", "#8b5cf6"),
    ("area_accel","加速器 Accel", "#10b981"),
]
x = np.arange(len(cfgs))
bottom = np.zeros(len(cfgs))
for col_key, cname, color in comps:
    vals = np.array([base_rows[c][col_key] for c in cfgs])
    ax1.bar(x, vals, width=0.56, bottom=bottom, label=cname, color=color, edgecolor="white", linewidth=0.5)
    bottom += vals

ax1.axhline(600.0, color="#dc2626", linestyle="--", linewidth=1.8, label="预算上限 600 A")
for i, c in enumerate(cfgs):
    tot = base_rows[c]["area"]
    ax1.text(i, tot + 12, f"{tot:.1f} A", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8.8)
ax1.set_ylim(0, 990)
ax1.set_ylabel("芯片面积 A (1 A = 1 KB SRAM)", fontsize=10.5)
ax1.set_title("(a) 典型配置面积组成拆解 (减核+缩L2腾出加速器预算)", fontsize=11, fontweight="bold")
ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
ax1.legend(loc="upper right", fontsize=7.8, ncol=2, framealpha=0.92)

# Panel (b): Sensitivity of Area under 0.5x / 1.0x / 2.0x accel_mac
cand_keys = ["s16", "s18", "s09", "s06", "s04", "s05", "s03"]
cand_names = ["s16\n(L2+pe96)", "s18\n(L2+pe120)", "s09\n(L2+pe96)", "s06\n(L2+pe96)", "s04\n(L2+pe32)", "s05\n(NoL2+pe64)", "s03\n(dotp8)"]
xc = np.arange(len(cand_keys))
w = 0.25
v05 = [sens05[k]["area"] for k in cand_keys]
v10 = [base_rows[k]["area"] for k in cand_keys]
v20 = [sens20[k]["area"] for k in cand_keys]

b1 = ax2.bar(xc - w, v05, width=w, label="accel_mac = 0.5 A (乐观)", color="#38bdf8", edgecolor="white")
b2 = ax2.bar(xc,     v10, width=w, label="accel_mac = 1.0 A (基准)", color="#2563eb", edgecolor="white")
b3 = ax2.bar(xc + w, v20, width=w, label="accel_mac = 2.0 A (悲观)", color="#f97316", edgecolor="white")
ax2.axhline(600.0, color="#dc2626", linestyle="--", linewidth=1.8, label="600 A 预算红线")

for bars in (b2, b3):
    for rect in bars:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width()/2, h + 8, f"{h:.0f}", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold" if h > 600 else "normal",
                 color="#dc2626" if h > 600 else "#0f172a")

ax2.set_xticks(xc)
ax2.set_xticklabels(cand_names, fontsize=8.3)
ax2.set_ylim(0, 790)
ax2.set_ylabel("重算总面积 A", fontsize=10.5)
ax2.set_title("(b) accel_mac 敏感性分析：2.0× 下 s16 越线，冠军转至 s05", fontsize=11, fontweight="bold")
ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

plt.tight_layout()
plt.savefig("lab-report/images/fig2_breakdown_sens.png", dpi=220)
plt.close()
print("Generated Lab 7 figures successfully.")
