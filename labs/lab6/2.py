import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plots_dir = Path(__file__).resolve().parent / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)

N = 100
I = np.random.rand(N) * 3

bloc = np.zeros(N)
bloc[:20] = 1

fig, axes = plt.subplots(4, 2, figsize=(10, 8))
axes[0, 0].set_title("Semnal aleator")
axes[0, 1].set_title("Bloc dreptunghiular")

for coloana, x in enumerate([I, bloc]):
    for i in range(4):
        if i > 0:
            x = np.convolve(x, x)
        ax = axes[i, coloana]
        ax.plot(x)
        ax.grid(True)


fig.tight_layout()
fig.savefig(plots_dir / "plot_2.pdf")
