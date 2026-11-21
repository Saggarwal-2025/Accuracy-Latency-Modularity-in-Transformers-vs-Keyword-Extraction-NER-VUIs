#!/usr/bin/env python3
"""Bar chart of sentence exact-match per probe (95% bootstrap CI) against the control.

Reads results/structure_probe_results.json, writes results/structure_probe_exact_match.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, INK, INK2, MUTED, BLUE, GREY = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#2a78d6", "#b9b7b0"

with open(os.path.join(HERE, "results", "structure_probe_results.json"), encoding="utf-8") as fh:
    res = json.load(fh)["probes"]
control = res["P00_control_in_distribution"]
items = sorted(res.items(), key=lambda kv: kv[1]["sentence_exact"], reverse=True)

fig, ax = plt.subplots(figsize=(10, 11), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
labels, vals, lo, hi, colors = [], [], [], [], []
for name, r in items:
    labels.append(f"{name.split('_', 1)[0]}  {name.split('_', 1)[1].replace('_', ' ')}")
    vals.append(r["sentence_exact"])
    lo.append(r["sentence_exact"] - r["sentence_exact_ci95"][0])
    hi.append(r["sentence_exact_ci95"][1] - r["sentence_exact"])
    colors.append(GREY if name == "P00_control_in_distribution" else BLUE)
y = range(len(items))[::-1]
ax.barh(list(y), vals, color=colors, height=0.62, xerr=[lo, hi], error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 0})
ax.axvline(control["sentence_exact"], color=INK2, linestyle=(0, (4, 3)), linewidth=1)
ax.text(control["sentence_exact"] + 0.008, len(items) - 0.2, f"control {control['sentence_exact']:.2f}", color=INK2, fontsize=9, ha="left", va="bottom")
for yi, v, h in zip(y, vals, hi):
    ax.text(v + h + 0.01, yi, f"{v:.2f}", va="center", ha="left", color=INK2, fontsize=8.5)
ax.set_yticks(list(y))
ax.set_yticklabels(labels, fontsize=9, color=INK)
ax.set_xlim(0, 1.0)
ax.set_xlabel("sentence exact-match (all word labels correct), 95% bootstrap CI", color=INK2, fontsize=9.5)
ax.set_title("GAMEBERT on unseen sentence structures, in-distribution vocabulary\n(n = 600–3000 Chatette sentences per probe)",
             color=INK, fontsize=12, loc="left", pad=14)
ax.tick_params(axis="x", colors=MUTED, labelsize=9)
ax.tick_params(axis="y", length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.xaxis.grid(True, color="#e6e4df", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
out = os.path.join(HERE, "results", "structure_probe_exact_match.png")
fig.savefig(out, dpi=160, facecolor=SURFACE)
print("wrote", out)
