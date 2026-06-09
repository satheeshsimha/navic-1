import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaincc

# ==================================================
# PARAMETERS
# ==================================================
N = 40960                 # Samples per 10 ms NavIC code period
Ndoppler = 201*64            # Doppler bins
Msearch = Ndoppler * N
target_pfa = 1e-3

# ==================================================
# LOAD SIMULATION DATA
# ==================================================
pnr_sim = np.loadtxt("pnr.txt")
pfa_sim = np.loadtxt("pfa.txt")

# Remove zero PFA values because semilog-y cannot plot zero
valid = pfa_sim > 0
pnr_sim = pnr_sim[valid]
pfa_sim = pfa_sim[valid]

# Sort simulation data by PNR
sort_idx = np.argsort(pnr_sim)
pnr_sim = pnr_sim[sort_idx]
pfa_sim = pfa_sim[sort_idx]

# ==================================================
# THEORETICAL PFA
# Start threshold from 2.2
# ==================================================
gamma_min = 2.2
gamma_max = max(np.max(pnr_sim), 3.8)

gamma_th = np.linspace(gamma_min, gamma_max, 3000)

# Q20(0, sqrt(40 gamma))
# Q_M(0,b) = gammaincc(M, b^2/2)
# b^2/2 = 20 gamma
Q20 = gammaincc(20, 20 * gamma_th)

# Pfa = 1 - [1 - Q20]^(201N)
# Numerically stable form
pfa_theory = -np.expm1(Msearch * np.log1p(-Q20))

# ==================================================
# FUNCTION TO FIND THRESHOLD AT TARGET PFA
# ==================================================
def threshold_at_pfa(x, y, target):
    x = np.asarray(x)
    y = np.asarray(y)

    valid = (y > 0) & np.isfinite(y) & np.isfinite(x)
    x = x[valid]
    y = y[valid]

    idx = np.argsort(y)
    y_sorted = y[idx]
    x_sorted = x[idx]

    y_unique, unique_idx = np.unique(y_sorted, return_index=True)
    x_unique = x_sorted[unique_idx]

    return np.interp(target, y_unique, x_unique)

pnr_sim_target = threshold_at_pfa(pnr_sim, pfa_sim, target_pfa)
pnr_theory_target = threshold_at_pfa(gamma_th, pfa_theory, target_pfa)

print(f"Simulation threshold at Pfa = {target_pfa}: {pnr_sim_target:.4f}")
print(f"Theoretical threshold at Pfa = {target_pfa}: {pnr_theory_target:.4f}")

# ==================================================
# PLOT SETTINGS
# ==================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
})

plt.figure(figsize=(14,8))

# ==================================================
# PLOT BOTH CURVES
# ==================================================
plt.semilogy(
    pnr_sim,
    pfa_sim,
    color="red",
    linewidth=2.5,
    label="Simulation PFA"
)

plt.semilogy(
    gamma_th,
    pfa_theory,
    color="blue",
    linewidth=2.5,
    linestyle="--",
    label="Theoretical PFA"
)

# ==================================================
# TARGET PFA LINE
# ==================================================
plt.axhline(
    target_pfa,
    color="black",
    linestyle=":",
    linewidth=2
)

plt.text(
    gamma_min + 0.05,
    target_pfa * 1.2,
    r"$\mathbf{P_{fa}=10^{-3}}$",
    fontsize=18,
    fontweight="bold",
    color="black"
)

# ==================================================
# VERTICAL THRESHOLD LINES
# ==================================================
plt.axvline(
    pnr_sim_target,
    color="red",
    linestyle=":",
    linewidth=2
)

plt.axvline(
    pnr_theory_target,
    color="blue",
    linestyle=":",
    linewidth=2
)

plt.scatter(
    pnr_sim_target,
    target_pfa,
    s=60,
    color="red",
    zorder=5
)

plt.scatter(
    pnr_theory_target,
    target_pfa,
    s=60,
    color="blue",
    zorder=5
)

# ==================================================
# ANNOTATIONS - avoid crisscrossing
# ==================================================

# Simulation annotation: right and below
plt.annotate(
    f"Simulation\nThreshold = {pnr_sim_target:.2f}",
    xy=(pnr_sim_target, target_pfa),
    xytext=(pnr_sim_target + 0.35, target_pfa * 2),
    arrowprops=dict(
        arrowstyle="->",
        linewidth=1.8,
        color="red",
        connectionstyle="arc3,rad=-0.25"
    ),
    fontsize=18,
    fontweight="bold",
    color="black",
    ha="center",
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", linewidth=1.5)
)

# Theoretical annotation: left and above
plt.annotate(
    f"Theoretical\nThreshold = {pnr_theory_target:.2f}",
    xy=(pnr_theory_target, target_pfa),
    xytext=(pnr_theory_target - 0.65, target_pfa * 12),
    arrowprops=dict(
        arrowstyle="->",
        linewidth=1.8,
        color="blue",
        connectionstyle="arc3,rad=0.25"
    ),
    fontsize=18,
    fontweight="bold",
    color="black",
    ha="center",
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="blue", linewidth=1.5)
)

# ==================================================
# LABELS
# ==================================================
plt.xlabel("Peak to Noise Ratio", fontsize=18, fontweight="bold", color="black")
plt.ylabel(r"Probability of False Alarm $(P_{fa})$", fontsize=18, fontweight="bold", color="black")
#plt.title("Probability of False Alarm vs Peak to Noise Ratio",
#          fontsize=20, fontweight="bold", color="black")

# ==================================================
# AXIS STYLE
# ==================================================
ax = plt.gca()

for label in ax.get_xticklabels():
    label.set_fontweight("bold")
    label.set_color("black")

for label in ax.get_yticklabels():
    label.set_fontweight("bold")
    label.set_color("black")

for spine in ax.spines.values():
    spine.set_color("black")
    spine.set_linewidth(1.3)
    
plt.tick_params(axis='both', which='major', labelsize=18)
plt.grid(True, which="both", linestyle="--", linewidth=0.5, color="black", alpha=0.4)

# Important: x-axis starts from 2.2
plt.xlim(gamma_min, gamma_max)
plt.ylim(1e-4, 1.2)

plt.legend(
    fontsize=18,
    frameon=True,
    prop={"weight": "bold"}
)

plt.tight_layout()

plt.savefig("simulation_vs_theoretical_pfa_from_2p2.pdf",
            bbox_inches="tight",
            dpi=600)

plt.show()
