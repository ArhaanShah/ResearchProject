import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("trace-data/cluster_job_log") as f:
    jobs = json.load(f)

ts = np.array([float(j["submitted_time"].replace("-", "").replace(":", "").replace(" ", "")) for j in jobs])
ts = np.sort(ts)
ts_sec = (ts - ts[0]) / 100.0

bin_size = 300
nbins = int(np.ceil(ts_sec.max() / bin_size))
counts, edges = np.histogram(ts_sec, bins=nbins, range=(0, ts_sec.max()))
bin_centers = edges[:-1] + bin_size / 2
iod = counts.var() / counts.mean()
ac_lag1 = np.corrcoef(counts[:-1], counts[1:])[0, 1]

zoom_h = 24
zm = bin_centers / 3600 <= zoom_h
tz = bin_centers[zm] / 3600
cz = counts[zm]
ymax = float(cz.max()) * 1.2

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(tz, cz, width=5/60 * 0.9, color="#1f77b4", edgecolor="white", linewidth=0.4, alpha=0.85)
ax.set_xlabel("Time from trace start (h)", fontsize=12)
ax.set_ylabel("Job arrivals", fontsize=12)
ax.set_title(f"Philly Trace: Job Arrivals per 5-min Bin\n(first {zoom_h:.0f} of {ts_sec.max()/3600:.0f} hours)",
             fontsize=12, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
ax.set_xlim(0, zoom_h)
ax.set_ylim(0, ymax)
ax.text(0.66, 0.93,
        f"Index of dispersion  I = {iod:.1f}  (Poisson = 1.0)\n"
        f"Lag-1 autocorrelation  ρ(1) = {ac_lag1:.3f}",
        transform=ax.transAxes, fontsize=9.5, va="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", edgecolor="gray", alpha=0.9))

plt.tight_layout()
plt.savefig("inter_arrival_bins.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"I={iod:.1f}, ρ(1)={ac_lag1:.3f}, trace span={ts_sec.max()/3600:.0f}h")
print("Saved inter_arrival_bins.png")