"""Operator identities and third-moment equations used in the paper (J = 1).

Matrices are truncations of the chain; the state stays far from the cut,
so the identities are tested on psi_t to rounding / finite-difference accuracy.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal

def run(lam, t, L, h=1e-4):
    q = np.exp(-lam); s = 1 - q
    n = np.arange(L)
    b = np.sqrt((1 - q ** n[1:]) / s)
    ev, U = eigh_tridiagonal(np.zeros(L), b)
    psi = lambda tt: U @ (np.exp(-1j * tt * ev) * U[0])
    a = np.diag(b, 1).astype(complex)
    ad = a.T.conj()
    N = np.diag(n).astype(complex)
    Q = np.diag(q ** n).astype(complex)
    H = a + ad
    A = 1j * (a - ad)

    def moments(tt):
        p = psi(tt)
        av = lambda O: np.vdot(p, O @ p)
        nb = av(N).real; m = av(A).real; g = av(Q).real
        X = N - nb * np.eye(L); B = A - m * np.eye(L)
        Xp = X @ p; Bp = B @ p
        V = np.vdot(Xp, Xp).real; v = np.vdot(Bp, Bp).real
        W = np.vdot(Xp, Bp).real
        M0 = np.vdot(Xp, X @ Xp).real
        XXp = X @ Xp; XBp = X @ Bp; BBp = B @ Bp; BXp = B @ Xp
        M1 = (np.vdot(XXp, Bp) + np.vdot(Xp, BXp) + np.vdot(Bp, XXp)).real / 3
        M2 = (np.vdot(Xp, BBp) + np.vdot(Bp, XBp) + np.vdot(BBp, Xp)).real / 3
        M3 = np.vdot(Bp, BBp).real
        G = q ** n - g
        C = np.vdot(G * p, Bp).real
        dd = (Q @ A - A @ Q)            # [q^N, A]
        dc = -((dd) @ A - A @ (dd))     # [[A, q^N], A]
        out = dict(n=nb, m=m, g=g, V=V, v=v, W=W, M0=M0, M1=M1, M2=M2, M3=M3, C=C,
                   D=v - g * g,
                   XXG=np.sum((n - nb) ** 2 * G * np.abs(p) ** 2),
                   XGB=np.vdot((n - nb) * G * p, Bp).real,
                   GBB=np.vdot(G * p, BBp).real,
                   dbl=np.vdot(p, dc @ p).real,
                   xqn=np.sum((n - nb) * q ** n * np.abs(p) ** 2),
                   R=np.linalg.norm(XXp), Qn=np.linalg.norm(XBp), P=np.linalg.norm(BBp),
                   X2B=np.vdot(XXp, Bp).real, edge=np.sum(np.abs(p[-20:]) ** 2))
        return out

    o = moments(t); op = moments(t + h); om = moments(t - h)
    d = {k: (op[k] - om[k]) / (2 * h) for k in o}
    g, m, C, V, v, W = (o[k] for k in "g m C V v W".split())
    res = {
        "n' = m": d["n"] - m,
        "m' = 2g": d["m"] - 2 * g,
        "g'": d["g"] + (2 * s / (1 + q)) * (g * m + C),
        "V' = 2W": d["V"] - 2 * W,
        "W'": d["W"] - (v + 2 * o["xqn"]),
        "D algebraic": o["D"] - (4 * (1 - g) / s - (1 - g) ** 2 - m * m),
        "D'": d["D"] - 4 * ((1 + s * g / (1 + q)) * C + s * g * g * m / (1 + q)),
        "M0' = 3M1": d["M0"] - 3 * o["M1"],
        "M1'": d["M1"] - (2 * o["M2"] + 2 * o["XXG"]),
        "M2'": d["M2"] - (o["M3"] + 4 * o["XGB"] - (2 / 3) * d["g"]),
        "M3'": d["M3"] - (6 * o["GBB"] + o["dbl"]),
        "Re<X2 psi,B psi> = M1 + m/6": o["X2B"] - (o["M1"] + m / 6),
        "Re<X psi,B2 psi> = M2 - g/3": None,
    }
    p = psi(t)
    X = N - o["n"] * np.eye(L); B = A - m * np.eye(L)
    res["Re<X psi,B2 psi> = M2 - g/3"] = np.vdot(X @ p, B @ (B @ p)).real - (o["M2"] - g / 3)
    bounds = {
        "v<=cosh^2": np.cosh(np.sqrt(2 * lam) * t) ** 2 - v,
        "V<=sinh^2/2lam": np.sinh(np.sqrt(2 * lam) * t) ** 2 / (2 * lam) - V,
        "||[[A,q],A]||<=4s": 4 * s - np.linalg.norm(
            (-((Q @ A - A @ Q) @ A - A @ (Q @ A - A @ Q)))[: L - 40, : L - 40], 2),
    }
    return res, bounds, o

for lam, t, L in [(0.5, 1.3, 140), (0.2, 3.0, 220), (0.05, 6.0, 320), (1.5, 2.0, 120)]:
    res, bounds, o = run(lam, t, L)
    print(f"lam={lam} t={t} edge={o['edge']:.1e} M=({o['M0']:.3f},{o['M1']:.3f},{o['M2']:.3f},{o['M3']:.3f})")
    print("   max identity residual:", max((abs(x), k) for k, x in res.items()))
    print("   bound slacks (>=0):", {k: float(round(x, 6)) for k, x in bounds.items()})

# initial values
res, bounds, o = run(0.3, 0.0, 60)
print("t=0: M0,M1,M2,M3,D =", [round(float(o[k]), 8) for k in "M0 M1 M2 M3 D".split()],
      " ||X^2,XB,B^2|| =", [round(float(o[k]), 6) for k in ("R", "Qn", "P")], "sqrt(2+q) =", np.sqrt(2 + np.exp(-0.3)))
