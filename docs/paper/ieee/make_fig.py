"""Hình ablation theo phương thức chứng cứ cho bài báo, đọc kết quả từ docs/paper/results (không nhập tay)."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Phông Times (giống IEEEtran) và nhúng phông TrueType để qua kiểm tra IEEE PDF eXpress.
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})

RES = Path(__file__).resolve().parents[1] / "results"
STEPS = ["LGBM[LEDGER]", "LGBM[LEDGER+EINV]", "LGBM[LEDGER+EINV+DOCS]",
         "LGBM[LEDGER+EINV+DOCS+POST]", "LGBM[LEDGER+EINV+DOCS+POST+MASTER]"]
LABELS = ["Ledger*", "+E-invoice", "+Delivery", "+Post-period", "+Master"]


def load(pattern):
    return [json.load(open(f, encoding="utf-8"))["results"] for f in sorted(glob.glob(str(RES / pattern)))]


S = load("t3_vietrevaudit_v3_S*_seed0.json")   # ba seed sinh dữ liệu
M = load("t3_vietrevaudit_v3_M_seed0.json")
assert len(S) == 3 and len(M) == 1, (len(S), len(M))

fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.55), sharey=True)
for ax, split, title in zip(axes, ("test_temporal", "test_company"), ("Next year (test_temporal)", "New companies (test_company)")):
    sm = np.array([[r[s][split]["recall_at_B"] for s in STEPS] for r in S])
    ax.errorbar(range(5), sm.mean(0), yerr=sm.std(0, ddof=1), marker="o", ms=3, lw=1, capsize=2, label="Scale S (3 seeds, mean $\pm$ sd)")
    ax.plot(range(5), [M[0][s][split]["recall_at_B"] for s in STEPS], marker="s", ms=3, lw=1, ls="--", label="Scale M")
    ax.axhline(M[0]["RULES"][split]["recall_at_B"], color="gray", lw=0.8, ls=":", label="Rules (optimistic), M")
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(LABELS, rotation=40, ha="right", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Recall@3%", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(pad=0.4, rect=(0, 0.07, 1, 1))
fig.savefig(Path(__file__).with_name("fig_ablation.pdf"))
print("ok")
