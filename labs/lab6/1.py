import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plots_dir = Path(__file__).resolve().parent / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)

def f(x, B = 1):
    return np.sinc(B * x) * np.sinc(B * x)

def x__(t, x, T_s):
    N = len(x)
    n = np.arange(N) - N // 2
    return np.sum(np.sinc((t - (n * T_s)) / T_s) * x)

N = 1000
I = ((np.arange(2* N) - N) / N) * 3
F = f(I)

plt_points = []
plt_sum = []

frecv = [1, 1.5, 2, 4]
for freq in frecv:
    T_s = 1 / freq
    points = np.arange(np.ceil((3 // T_s) + 1)) / freq
    points = np.concatenate((-np.flip(points[1::]), points))
    plt_points.append(points)

    x = f(points)
    reconstructie = []
    for t in I:
        reconstructie.append(x__(t, x, T_s))
    plt_sum.append(reconstructie)

i = 0

fig, axes = plt.subplots(2, 2)
for ax in axes.flat:
    ax.plot(I, F)
    ax.grid(True)
    ax.set_xlim(-3, 3)

    markerline, _, _ = ax.stem(plt_points[i], f(plt_points[i]), linefmt="C1-", markerfmt="C1o", basefmt=" ")    
    markerline.set_markersize(3)

    ax.plot(I, plt_sum[i], "g:")

    i += 1

fig.tight_layout()
fig.savefig(plots_dir / "plot_1.pdf")

