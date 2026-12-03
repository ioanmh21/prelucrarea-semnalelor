import numpy as np

N = 5
p = np.random.randint(-5, 6, N + 1)
q = np.random.randint(-5, 6, N + 1)

r_direct = np.zeros(2 * N + 1, dtype=int)
for i in range(N + 1):
    for j in range(N + 1):
        r_direct[i + j] += p[i] * q[j]

P = np.fft.fft(p, 2 * N + 1)
Q = np.fft.fft(q, 2 * N + 1)
r_fft = np.rint(np.fft.ifft(P * Q).real).astype(int)

print("p =", p)
print("q =", q)
print("r (direct) =", r_direct)
print("r (FFT)    =", r_fft)
