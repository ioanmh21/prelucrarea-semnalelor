import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plots_dir = Path(__file__).resolve().parent / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)


def dreptunghiulara(N):
    return np.ones(N)


def hanning(N):
    n = np.arange(N)
    return 0.5 * (1 - np.cos(2 * np.pi * n / N))


Nw = 200
f = 100
A = 1
phi = 0
fs = 2000
t = np.arange(Nw) / fs
x = A * np.sin(2 * np.pi * f * t + phi)

fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, sharey=True)
axes[0].plot(t, x * dreptunghiulara(Nw))
axes[1].plot(t, x * hanning(Nw))

for ax in axes:
    ax.grid(True)

fig.tight_layout()
fig.savefig(plots_dir / "plot_5.pdf")
