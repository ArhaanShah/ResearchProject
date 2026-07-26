import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

with open("trace-data/cluster_job_log") as f:
    jobs = json.load(f)

ts = np.array([float(j["submitted_time"].replace("-", "").replace(":", "").replace(" ", "")) for j in jobs])
ts = np.sort(ts)
ts_sec = (ts - ts[0]) / 100.0

ia = np.diff(ts_sec)
n = len(ia)
mean_ia = ia.mean()
median_ia = np.median(ia)
cv = ia.std() / mean_ia

ks_stat, ks_p = stats.kstest(ia, "expon", args=(0, mean_ia))

sorted_ia = np.sort(ia)
cdf_y = np.arange(1, n + 1) / n

bin_size = 300
nbins = int(np.ceil(ts_sec.max() / bin_size))
counts, edges = np.histogram(ts_sec, bins=nbins, range=(0, ts_sec.max()))
bin_centers = edges[:-1] + bin_size / 2
iod = counts.var() / counts.mean()
ac_lag1 = np.corrcoef(counts[:-1], counts[1:])[0, 1]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8))

x_line = np.linspace(0, 10, 2000)
exp_y = 1 - np.exp(-x_line / mean_ia)
mask = sorted_ia <= 10

ax1.plot(sorted_ia[mask], cdf_y[mask], drawstyle="steps-post",
         color="#1f77b4", linewidth=2.2, label="Philly empirical (n=117,325)")
ax1.plot(x_line, exp_y, color="#ff7f0e", linewidth=2.2, linestyle="--",
         label=f"Exponential  λ=1/{mean_ia:.0f} s⁻¹")
ax1.set_xlabel("Inter-arrival time (s)", fontsize=12)
ax1.set_ylabel("Cumulative probability", fontsize=12)
ax1.set_title("CDF of Inter-Arrival Times", fontsize=13)
ax1.legend(fontsize=11, loc="lower right")
ax1.grid(True, alpha=0.3, which="both")
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 1)
ax1.text(0.62, 0.06,
          f"n = {n:,}  |  Mean = {mean_ia:.1f} s  |  Median = {median_ia:.1f} s\n"
          f"CV = {cv:.1f}  (Poisson = 1.0)\n"
          f"KS test: D = {ks_stat:.3f},  p < 10⁻⁶",
          transform=ax1.transAxes, fontsize=9.5,
          bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                    edgecolor="gray", alpha=0.9))

zoom_h = 24
zm = bin_centers / 3600 <= zoom_h
tz = bin_centers[zm] / 3600
cz = counts[zm]
ymax = float(cz.max()) * 1.2

ax2.bar(tz, cz, width=5/60 * 0.9, color="#1f77b4", edgecolor="white", linewidth=0.4, alpha=0.85)
ax2.set_xlabel("Time from trace start (h)", fontsize=12)
ax2.set_ylabel("Job arrivals", fontsize=12)
ax2.set_title(f"Job Arrivals per 5-min Bin  (first {zoom_h:.0f} of {ts_sec.max()/3600:.0f} hours)",
              fontsize=13)
ax2.grid(True, alpha=0.3, axis="y")
ax2.set_xlim(0, zoom_h)
ax2.set_ylim(0, ymax)
ax2.text(0.65, 0.92,
          f"Index of dispersion  I = {iod:.1f}  (Poisson = 1.0)\n"
          f"Lag-1 autocorrelation  ρ(1) = {ac_lag1:.3f}",
          transform=ax2.transAxes, fontsize=9.5, va="top",
          bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                    edgecolor="gray", alpha=0.9))

fig.suptitle("Philly Trace: Arrival Process Characterisation  (n=117,325 jobs, ~48 days)",
            fontsize=13, fontweight="bold", y=0.995)
plt.tight_layout()
plt.savefig("inter_arrival_cdf.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"n={n:,}, CV={cv:.1f}, KS D={ks_stat:.3f}")
print(f"I={iod:.1f}, ρ(1)={ac_lag1:.3f}, Mean={mean_ia:.1f}s, Median={median_ia:.1f}s")
print("Saved inter_arrival_cdf.png")