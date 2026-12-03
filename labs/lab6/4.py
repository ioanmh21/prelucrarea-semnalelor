import numpy as np

N = 20
t = np.arange(N)
a = np.random.uniform(0.1, 0.5)
x = np.exp(-a * t)

d = 5
y = np.roll(x, d)

X = np.fft.fft(x)
Y = np.fft.fft(y)

#valoarea maxima e la deplasarea d.
formula1 = np.fft.ifft(np.conj(X) * Y).real

formula2 = np.fft.ifft(Y / X).real

print(np.argmax(formula1))
print(np.argmax(formula2))
