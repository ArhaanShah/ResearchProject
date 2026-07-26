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

burst_median = np.median(ia[ia <= 60])
x_log = np.logspace(-2, 5, 3000)
exp_cdf = 1 - np.exp(-x_log / burst_median)

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(sorted_ia, cdf_y, drawstyle="steps-post",
        color="#1f77b4", linewidth=2.2, label="Philly empirical (n=117,325)")
ax.plot(x_log, exp_cdf, color="#2ca02c", linewidth=2.0, linestyle=":",
        label=f"Exp fit (burst region)  λ = 1/{burst_median:.2f} s$^{{-1}}$")

ax.set_xscale("log")
ax.set_xlabel("Inter-arrival time (s)", fontsize=12)
ax.set_ylabel("Cumulative probability", fontsize=12)
ax.set_title("Philly Trace: CDF of Inter-Arrival Times (log-scale)\n"
             "(n = 117,325 jobs, ~48 days)", fontsize=12, fontweight="bold")
ax.legend(fontsize=11, loc="lower right", framealpha=0.9)
ax.grid(True, alpha=0.3, which="both")
ax.set_xlim(1e-2, 1e5)
ax.set_ylim(0, 1)

ax.axvline(1, color="gray", linestyle=":", alpha=0.5, linewidth=1)
ax.text(1.2, 0.03, "1 s", fontsize=9, color="gray")
ax.axvline(60, color="gray", linestyle=":", alpha=0.5, linewidth=1)
ax.text(62, 0.03, "60 s", fontsize=9, color="gray")

plt.tight_layout()
plt.savefig("inter_arrival_cdf.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"n={n:,}, CV={cv:.1f}, KS D={ks_stat:.3f}, Mean={mean_ia:.1f}s, Median={median_ia:.2f}s")
print(f"Burst-region λ = 1/{burst_median:.2f} s⁻¹")
print("Saved inter_arrival_cdf.png")