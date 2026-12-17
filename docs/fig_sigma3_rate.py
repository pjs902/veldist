"""SIGMA3_RATE trade-off illustration for docs/validation.md.

Plots the measured per-bin LOSVD coverage (Gaussian, skew-normal, Student-t)
and mean h3+h4 coverage from docs/validation.md against SIGMA3_RATE, showing
that tightening the deviation prior degrades per-bin calibration even when
v_mean and sigma remain flat. Run from the docs/ directory.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
INK = "#111111"
GRAY = "#7F7F7F"

# Measured values from docs/validation.md
rates = [0.35, 1.0, 5.0, 10.0]
gaussian = [0.724, 0.730, 0.716, None]
skew = [0.710, 0.680, 0.609, None]
student_t = [0.709, 0.687, 0.646, None]
h3h4 = [0.603, 0.570, 0.393, 0.312]

fig, ax = plt.subplots(figsize=(10.5, 6.8))

series = [
    (gaussian, r"Per-bin coverage (Gaussian)", "o", BLUE),
    (skew, r"Per-bin coverage (skew-normal)", "s", VERMILION),
    (student_t, r"Per-bin coverage (Student-$t$)", "^", TEAL),
]
for ys, label, marker, color in series:
    xs = [r for r, y in zip(rates, ys) if y is not None]
    yv = [y for y in ys if y is not None]
    ax.plot(
        xs,
        yv,
        marker=marker,
        color=color,
        linewidth=2.4,
        markersize=9.5,
        markeredgecolor=INK,
        label=label,
        zorder=4,
    )

ax.plot(
    rates,
    h3h4,
    marker="D",
    color=INK,
    linewidth=2.8,
    markersize=9.5,
    label=r"$h_3 + h_4$ mean coverage",
    zorder=5,
)

ax.axhline(0.68, color=GRAY, linewidth=1.8, linestyle="--", label=r"Nominal target ($0.68$)", zorder=2)
ax.axvline(0.35, color=VERMILION, linewidth=1.8, linestyle=":", alpha=0.85, zorder=2)
ax.text(
    0.38,
    0.795,
    r"Default: $\texttt{SIGMA3\_RATE} = 0.35$",
    fontsize=17,
    color=VERMILION,
    va="top",
    ha="left",
)

ax.set_xscale("log")
ax.set_xlim(0.28, 12.5)
ax.set_ylim(0.24, 0.83)
ax.set_xlabel(r"\texttt{SIGMA3\_RATE} (exponential prior rate on $\sigma_3$)")
ax.set_ylabel(r"Coverage (nominal $0.68$)")
ax.set_title(r"Per-bin and higher-moment coverage vs.\ \texttt{SIGMA3\_RATE}", pad=12)
ax.legend(loc="lower left", fontsize=16.5)

fig.savefig("images/fig_sigma3_rate.png", dpi=240)
print("Saved: images/fig_sigma3_rate.png")
