"""Bounds at all q and t, the exact formula for <q^{-n}>, late times, finite size (J = 1)."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import quad
from walk import moments, phi, upper_X, chain


def rho(q, th, M=4000):
    """spectral density in theta, by the product"""
    k = q ** np.arange(M)
    k = k[k > 1e-18]
    z = np.exp(2j * np.asarray(th)[..., None])
    return np.prod(1 - q ** np.arange(1, k.size + 1)) * np.abs(np.prod(1 - z * k, axis=-1)) ** 2 / (2 * np.pi)


def vq_series(q):
    m = np.arange(1, 400)
    return 4 / (np.pi * np.sqrt(1 - q)) * (1 + np.sum((-1.0) ** (m + 1) * q ** (m * (m - 1) / 2) * (1 + q ** m) / (4 * m ** 2 - 1)))


def Cq_series(q):
    m = np.arange(1, 400)
    return 1 + np.sum((-1.0) ** (m - 1) * q ** (m * (m + 1) / 2) * (1 + q ** m) / (1 - q ** m))


# 1. Phi_lambda <= <n> <= X <= Phi_{1-q}, variance, velocity variance, two-point function
worst = dict(low=1e9, mid=1e9, up=1e9, var_low=1e9, var_up=1e9, vA_low=1e9, vA_up=1e9, two_low=1e9, two_up=1e9, conj=-1e9)
for q in [1e-6, 0.02, 0.2, 0.5, 0.8, 0.95]:
    lam = -np.log(q); s = 1 - q
    ts = [0.01, 0.1, 0.5, 1, 2, 4, 8, 16]
    X = upper_X(q, ts)
    for t, x in zip(ts, X):
        d = moments(q, t, L=int(2 / np.sqrt(s) * t + 120))
        tol = 1e-10 * max(1, d["n"])
        n = d["n"]; y = q ** n
        worst["low"] = min(worst["low"], (n - phi(lam, t)) / max(1, n))
        worst["mid"] = min(worst["mid"], (x - n) / max(1, n))
        worst["up"] = min(worst["up"], (phi(s, t) - x) / max(1, n))
        worst["var_low"] = min(worst["var_low"], d["V"] - np.tanh(np.sqrt(lam) * t) ** 2 / lam)
        worst["var_up"] = min(worst["var_up"], t * t * min(1 + lam / 3, 3) - d["V"])
        worst["vA_low"] = min(worst["vA_low"], d["v"] - d["g"] ** 2)
        worst["vA_up"] = min(worst["vA_up"], min(1 + lam / 3, 3) - d["v"])
        worst["two_low"] = min(worst["two_low"], d["g"] - y)
        worst["two_up"] = min(worst["two_up"], (1 - s / lam) * (1 - y) - (d["g"] - y))
        if t >= 0.1:
            worst["conj"] = max(worst["conj"], d["v"])
print("slacks (all should be >= -1e-10):", {k: float(f"{v:.2e}") for k, v in worst.items() if k != "conj"})
print("max Var A over t >= .1:", round(float(worst["conj"]), 6))

# 2. exact formula  <q^{-n}> = 1 + int sinh^2(Omega t sin th)/sin^2 th rho
for q, t in [(0.2, 0.3), (0.5, 1.0), (0.8, 2.0)]:
    lam = -np.log(q); Om = np.sqrt(np.expm1(lam))
    from walk import psi
    p = psi(q, t, L=90)
    lhs = np.sum(np.abs(p) ** 2 * q ** (-np.arange(p.size, dtype=float)))
    rhs = 1 + quad(lambda th: np.sinh(Om * t * np.sin(th)) ** 2 / np.sin(th) ** 2 * rho(q, th), 0, np.pi, epsabs=1e-14, epsrel=1e-14)[0]
    print(f"exact formula q={q} t={t}: relative difference {abs(lhs - rhs) / rhs:.1e}")

# 3. late times
for q in [0.0 + 1e-12, 0.3, 0.8]:
    s = 1 - q
    EV = quad(lambda th: 2 / np.sqrt(s) * np.sin(th) * rho(q, th), 0, np.pi, epsrel=1e-12)[0]
    t = 60 * np.sqrt(s)
    d = moments(q, t, L=int(2 / np.sqrt(s) * t + 160))
    print(f"q={q:.1f}: v_q series {vq_series(q):.10f} quadrature {EV:.10f};  v_q t - <n(t)> = {vq_series(q) * t - d['n']:.6f}  C_q = {Cq_series(q):.6f}")

# 4. finite chain of L sites: <cos(pi r n/L)> at t = s L against E cos(pi r s V)
for q in [0.5, 0.8]:
    s = 1 - q
    for L in [200, 800, 3200]:
        ev, U = eigh_tridiagonal(np.zeros(L), chain(q, L))
        err = 0
        for sc in [0.25, 0.75, 1.5]:
            p = U @ (np.exp(-1j * sc * L * ev) * U[0])
            for r in [1, 2]:
                lhs = np.sum(np.abs(p) ** 2 * np.cos(np.pi * r * np.arange(L) / L))
                rhs = quad(lambda th: np.cos(np.pi * r * sc * 2 / np.sqrt(s) * np.sin(th)) * rho(q, th), 0, np.pi, limit=400)[0]
                err = max(err, abs(lhs - rhs))
        print(f"finite chain q={q} L={L}: max error {err:.4f}")
