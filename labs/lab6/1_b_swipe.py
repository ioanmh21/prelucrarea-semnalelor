from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def f(x, B = 1):
    return np.sinc(B * x) * np.sinc(B * x)


def x__(t, x, T_s):
    N = len(x)
    n = np.arange(N) - N // 2
    return np.sum(np.sinc((t - (n * T_s)) / T_s) * x)


N = 1000
I = ((np.arange(2 * N) - N) / N) * 3
valori_B = [0.5, 1, 2]
frecv = [1, 1.5, 2, 4]

fig, axes = plt.subplots(len(valori_B), len(frecv), figsize=(12, 7),
                         sharex=True, sharey=True, squeeze=False)
for B, rand in zip(valori_B, axes):
    F = f(I, B)
    rand[0].set_ylabel(f"B = {B}\nAmplitudine")

    for freq, ax in zip(frecv, rand):
        T_s = 1 / freq
        points = np.arange(int(3 * freq) + 1) / freq
        points = np.concatenate((-np.flip(points[1:]), points))
        x = f(points, B)

        reconstructie = []
        for t in I:
            reconstructie.append(x__(t, x, T_s))

        original, = ax.plot(I, F, color="C0", label="Semnal original")
        markerline, _, _ = ax.stem(points, x, linefmt="C1-", markerfmt="C1o", basefmt=" ")
        markerline.set(markersize=3, label="Eșantioane")
        reconstruit, = ax.plot(I, reconstructie, "g:", label="Reconstrucție")
        ax.set_xlim(-3, 3)
        ax.grid(True)

for freq, ax in zip(frecv, axes[0]):
    ax.set_title(f"Fs = {freq} Hz")
for ax in axes[-1]:
    ax.set_xlabel("t [s]")

fig.legend(handles=[original, markerline, reconstruit], loc="upper center", ncol=3)
fig.subplots_adjust(left=0.10, right=0.98, bottom=0.09, top=0.89, wspace=0.14, hspace=0.14)

plots_dir = Path(__file__).resolve().parent / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(plots_dir / "plot_1_b_swipe.pdf")


# frecventa minima de esantionare creste la 2 * B