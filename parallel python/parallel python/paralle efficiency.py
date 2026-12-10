"""Plot strong-scaling efficiency from the timings in Part B, section 2.5."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

workers = [1, 2, 4, 8]
timings = {
    "OpenMP": [15.916211, 8.273755, 5.705099, 5.836076],
    "MPI": [10.249290, 35.538123, 64.856880, 89.080285],
}
styles = {"OpenMP": ("#2878B5", "o"), "MPI": ("#E07A25", "s")}

fig, ax = plt.subplots(figsize=(8.8, 5.6), layout="constrained")
for method, seconds in timings.items():
    efficiency = [100 * seconds[0] / (p * t) for p, t in zip(workers, seconds)]
    color, marker = styles[method]
    ax.plot(workers, efficiency, color=color, marker=marker, linewidth=2,
            label=method)
    print(method, [round(value, 2) for value in efficiency])

ax.axhline(100, color="#657181", linestyle="--", linewidth=1, label="Ideal efficiency")
ax.set(xlabel="Number of workers", ylabel="Parallel efficiency (%)",
       xticks=workers, ylim=(0, 110))
fig.suptitle("Parallel efficiency vs. number of workers", fontsize=16)
ax.set_title("Fixed matrix order N = 2048", fontsize=10, color="#52616B", pad=10)
ax.spines[["top", "right"]].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#D9E0E7", linewidth=0.8)
ax.legend(frameon=False, loc="center right")
fig.savefig(Path(__file__).with_name("parallel_efficiency_fixed.png"), dpi=300, facecolor="white")
plt.close(fig)