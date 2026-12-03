import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

lab_dir = Path(__file__).resolve().parent
plots_dir = lab_dir / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)

trafic = np.loadtxt(lab_dir / "Train.csv", delimiter = ",", skiprows = 1, usecols = 2)
x = trafic[-3 * 24:]
ore = np.arange(len(x))

fig, ax = plt.subplots(figsize = (10, 5))
ax.plot(ore, x, color = "gray")
for w in [5, 9, 13, 17]:
    medie = np.convolve(np.concatenate((np.zeros(w - 1), x)), np.ones(w), "valid") / w
    ax.plot(ore, medie, label=f"Medie pe {w} ore")

ax.grid(True)
ax.legend()
fig.tight_layout()
fig.savefig(plots_dir / "plot_6_b.pdf")


# c
fs = 1 / 3600
fc = 1 / (12 * 3600)
Wn = fc / (fs / 2)
print(f"Frecventa de taiere: {fc:.6g} Hz")
print(f"Frecventa de taiere normalizata: {Wn:.4f}")

# d
from scipy import signal

b_b, a_b = signal.butter(5, Wn, btype="low")
b_c, a_c = signal.cheby1(5, 5, Wn, btype="low")

# e
x_b = signal.filtfilt(b_b, a_b, x)
x_c = signal.filtfilt(b_c, a_c, x)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(ore, x, color="gray", label="Trafic brut")
ax.plot(ore, x_b, label="Butterworth, ordin 5")
ax.plot(ore, x_c, label="Chebyshev, ordin 5, rp = 5 dB")
ax.grid(True)
ax.legend()
fig.tight_layout()
fig.savefig(plots_dir / "plot_6_e.pdf")

# butterworth, pastreaza mai bine amplitudinea ciclului zilnic

# f
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
for ax, rp in zip(axes.flat, [None, 0.5, 1, 5]):
    ax.plot(ore, x, color="gray", alpha=0.5, label="Trafic brut")
    for ordin in [3, 5, 7]:
        if rp is None:
            b, a = signal.butter(ordin, Wn, btype="low")
        else:
            b, a = signal.cheby1(ordin, rp, Wn, btype="low")
        ax.plot(ore, signal.filtfilt(b, a, x), label=f"Ordin {ordin}")

    ax.set_title("Butterworth" if rp is None else f"Chebyshev, rp = {rp} dB")
    ax.grid(True)

fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(plots_dir / "plot_6_f.pdf")
