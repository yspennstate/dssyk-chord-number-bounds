"""Numbers quoted in remarks of the paper (J = 1)."""
import numpy as np

from walk import moments

for q in (0.8, 0.9, 0.95):
    lam = -np.log(q)
    m = moments(q, 2 * lam ** -1.5)
    print("concentration q", q, "Var(lambda n)", lam ** 2 * m["V"], "norm", m["norm"], "edge", m["edge"])


def qpoch(a, q):
    P = np.ones_like(a)
    k = 0
    while q ** k > 1e-18:
        P = P * (1 - a * q ** k)
        k += 1
    return P


for q in (0.3, 0.5, 0.8):
    s = 1 - q
    th = np.linspace(1e-6, np.pi - 1e-6, 200001)
    cq = np.prod([1 - q ** k for k in range(1, 400)])
    r = cq * np.abs(qpoch(np.exp(2j * th), q)) ** 2 / (2 * np.pi)
    V = 2 / np.sqrt(s) * np.sin(th)
    ms = np.arange(1, 200)
    dPhi = 1 - 2 * sum(q ** j / (1 - q ** j) * np.cos(2 * j * th) for j in ms if q ** j > 1e-18)
    root = np.sqrt(r)
    fisher = np.trapezoid(np.gradient(root, th) ** 2, th)  # (1/4) int rho'^2/rho
    for t in (80.0, 320.0, 640.0):
        Y = t * V - dPhi
        mean = np.trapezoid(Y * r, th)
        var = np.trapezoid((Y - mean) ** 2 * r, th)
        print("variance q", q, "t", t, "exact", moments(q, t)["V"], "formula", var + fisher)
