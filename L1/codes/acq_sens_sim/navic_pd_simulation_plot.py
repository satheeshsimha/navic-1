import numpy as np
import matplotlib.pyplot as plt

# ---------------- DATA ----------------
snr = np.array([
-41.5, -40.5, -39.5, -38.5, -37.5, -36.5, -35.5, -34.5, -33.5,
-32.5, -31.5, -30.5, -29.5, -28.5, -27.5, -26.5, -25.5, -24.5,
-23.5, -22.5, -21.5, -20.5, -19.5, -18.5, -17.5, -16.5, -15.5,
-14.5, -13.5, -12.5, -11.5, -10.5, -9.5, -8.5, -7.5, -6.5,
-5.5, -4.5, -3.5, -2.5, -1.5, -0.5
])

th_36 = np.array([
0.0004,0.0028,0.0155,0.0614,0.1889,0.4172,0.72935,0.9299,0.9792,
0.98885,0.9929,0.99425,0.99675,0.99745,0.9977,0.99825,0.999,
0.9995,0.9994,0.9995,0.9998,0.99985,0.99975,0.9999,0.99995,
0.99995,0.99995,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
])

th_41 = np.array([
0,0,0.0024,0.0164,0.0717,0.2152,0.4842,0.8041,0.9618,0.9882,
0.9927,0.9933,0.9948,0.9969,0.9977,0.9987,0.9989,0.9993,0.9995,
0.9997,0.9999,0.9997,0.9998,0.9999,1,0.9997,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1
])

th_31 = np.array([
0.0051,0.0206,0.0732,0.1967,0.4154,0.7025,0.9101,0.9714,0.9832,
0.9889,0.992,0.9946,0.9959,0.9973,0.9977,0.9985,0.9993,0.9993,
0.9993,0.9996,0.9998,0.9998,0.9998,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1
])

# Avoid log issues
eps = 1e-6
th_36 = np.clip(th_36, eps, 1-eps)
th_41 = np.clip(th_41, eps, 1-eps)
th_31 = np.clip(th_31, eps, 1-eps)

# ---------------- FIND SNR @ Pd ----------------
def find_snr_at_pd(snr, pd, target=0.95):
    for i in range(len(pd)-1):
        if pd[i] <= target and pd[i+1] >= target:
            x1, x2 = snr[i], snr[i+1]
            y1, y2 = pd[i], pd[i+1]
            return x1 + (target - y1)*(x2 - x1)/(y2 - y1)
    return None

target_pd = 0.95

snr_36 = find_snr_at_pd(snr, th_36, target_pd)
snr_41 = find_snr_at_pd(snr, th_41, target_pd)
snr_31 = find_snr_at_pd(snr, th_31, target_pd)

# ---------------- STYLE ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
})

# ---------------- PLOT ----------------
plt.figure(figsize=(14,8))
line1, = plt.semilogy(snr, th_36, linewidth=4,  label='Threshold = 3.6')
line2, = plt.semilogy(snr, th_41, linewidth=4,  label='Threshold = 4.1')
line3, = plt.semilogy(snr, th_31, linewidth=4,  label='Threshold = 3.1')



lines = [line1, line2, line3]
snr_vals = [snr_36, snr_41, snr_31]

# Horizontal Pd line
plt.axhline(target_pd, linestyle='--', linewidth=2)
plt.text(min(snr)+1, target_pd*0.98, r'$P_d = 0.95$', fontsize=18, fontweight='bold')

# Vertical lines (limited to Pd)
for s, line in zip(snr_vals, lines):
    if s is not None:
        plt.plot([s, s], [1e-4, target_pd], linestyle='--', linewidth=2, color=line.get_color())

# ---------------- ANNOTATIONS ----------------
def annotate_point(x, y_text_offset, color):
    plt.scatter(x, target_pd, s=50, color=color)
    plt.annotate(
        f'SNR = {x:.2f} dB',
        xy=(x, target_pd),
        xytext=(x+4, y_text_offset),
        arrowprops=dict(arrowstyle='->', linewidth=1.8, color=color),
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.95),
        fontweight='bold', fontsize=18
    )

annotate_point(snr_36, 0.5, line1.get_color())
annotate_point(snr_41-0.35, 0.20, line2.get_color())
annotate_point(snr_31+0.5, 0.05, line3.get_color())

# ---------------- LABELS ----------------
plt.xlabel('SNR (dB)',fontsize=18)
plt.ylabel('Probability of Detection ($P_d$)',fontsize=18)
#plt.title('Simulated Detection Probability vs SNR', fontsize=20)

# ==================================================
# AXIS STYLE
# ==================================================
ax = plt.gca()

ax.tick_params(axis='x', labelsize=18)
ax.tick_params(axis='y', labelsize=18)

# Grid & legend
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
plt.legend(fontsize=18,frameon=False, loc='lower right')

# Limits
plt.ylim([1e-4, 1.4])
plt.xlim([min(snr), max(snr)])

plt.tight_layout()

# ---------------- SAVE ----------------
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

plt.savefig('ieee_plot_final.pdf', bbox_inches='tight')
plt.savefig('ieee_plot_final.png', dpi=600, bbox_inches='tight')

plt.show()

# Print values
print(f"SNR @ Pd=0.95:")
print(f"Threshold 3.6 : {snr_36:.2f} dB")
print(f"Threshold 4.1 : {snr_41:.2f} dB")
print(f"Threshold 3.1 : {snr_31:.2f} dB")
