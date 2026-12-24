"""Further figures, each set against one statement of the paper (J = 1)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from scipy.linalg import eigh_tridiagonal

from walk import chain, moments, phi, psi

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "legend.frameon": False,
    "legend.fontsize": 8, "pdf.fonttype": 42,
})
BLUE, ORANGE, GREEN, GOLD = "#0072B2", "#D55E00", "#009E73", "#E69F00"


def save(fig, name):
    fig.savefig(name, bbox_inches="tight", metadata={"CreationDate": None}, dpi=300)
    plt.close(fig)


def law(q, t):
    """probabilities p_n(t), cut where they reach the rounding floor"""
    p = np.abs(psi(q, t)) ** 2
    last = np.nonzero(p > 1e-26)[0].max()
    return p[: last + 1]


# two-point function -----------------------------------------------------------
def two_point(q, t, D):
    p = law(q, t)
    n = np.arange(p.size)
    return p @ q ** (D * n), q ** (D * (p @ n))


fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.4))
ts = np.linspace(0.01, 8, 120)
q = 0.2
for D, col in [(1.0, BLUE), (0.5, GREEN), (0.25, ORANGE)]:
    vals = np.array([two_point(q, t, D) for t in ts])
    a.semilogy(ts, vals[:, 0], color=col, label=rf"$\Delta={D:g}$")
    a.semilogy(ts, vals[:, 1], color=col, ls=":")
a.set_xlabel(r"$Jt$")
a.set_ylabel(r"$\langle q^{\Delta n}\rangle$ and $q^{\Delta\langle n\rangle}$")
a.legend(loc="lower left")
lams = np.logspace(np.log10(0.02), np.log10(2.5), 16)
for D, col, mk in [(1.0, BLUE, "o"), (0.5, GREEN, "s"), (0.25, ORANGE, "^")]:
    worst = []
    for lam in lams:
        qq = np.exp(-lam)
        tt = np.linspace(0.02, 4 / np.sqrt(min(lam, 1)), 160)
        d = [np.subtract(*two_point(qq, t, D)) for t in tt]
        worst.append(max(d))
        assert min(d) > -1e-10 and max(d) <= (lam / 2) ** D
    b.loglog(lams, worst, color=col, marker=mk, ms=3, lw=0.8, label=rf"$\Delta={D:g}$")
    b.loglog(lams, (lams / 2) ** D, color=col, ls="--", lw=0.8)
    print("two-point D", D, "worst/bound", max(np.array(worst) / (lams / 2) ** D))
b.set_xlabel(r"$\lambda$")
b.set_ylabel("largest difference over time")
b.legend(loc="lower right")
fig.tight_layout()
save(fig, "fig_twopoint.pdf")

# third moment and the size of the error ----------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.4))
taus = np.linspace(0, 4, 81)
for lam, col, ls in [(0.5, ORANGE, "--"), (0.1, BLUE, "-."), (0.03, GOLD, ":"), (0.01, GREEN, "-")]:
    q = np.exp(-lam)
    k3, err = [0.0], [0.0]
    for tau in taus[1:]:
        mm = moments(q, tau / np.sqrt(lam))
        lc = np.logaddexp(tau, -tau) - np.log(2)
        first = (tau * np.tanh(tau) - np.tanh(tau) ** 2) / 4
        k3.append(lam * mm["k3"])
        err.append((mm["n"] - 2 * lc / lam - first) / lam)
    a.plot(taus, k3, color=col, ls=ls, label=rf"$\lambda={lam:g}$")
    b.plot(taus, err, color=col, ls=ls, label=rf"$\lambda={lam:g}$")
    print("third", lam, "max |lam k3|", np.max(np.abs(k3)), "max |err/lam|", np.max(np.abs(err)))
a.set_xlabel(r"$\tau$")
a.set_ylabel(r"$\lambda\,\langle(n-\langle n\rangle)^3\rangle$")
a.legend(loc="upper left")
b.set_xlabel(r"$\tau$")
b.set_ylabel(r"remainder in (i), divided by $\lambda$")
b.legend(loc="upper left")
fig.tight_layout()
save(fig, "fig_third.pdf")


# exact formula and variance ----------------------------------------------------
def rho(q, th):
    z = np.exp(2j * th)
    P = np.ones_like(z)
    c, k = 1.0, 0
    while True:
        P *= 1 - z * q ** k
        if k:
            c *= 1 - q ** k
        k += 1
        if q ** k < 1e-17:
            break
    return c * np.abs(P) ** 2 / (2 * np.pi)


th = np.linspace(0, np.pi, 4001)[1:-1]
h = np.pi / 4000
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.4))
for q, col in [(0.2, BLUE), (0.5, GREEN), (0.8, ORANGE)]:
    Om = np.sqrt(1 / q - 1)
    r = rho(q, th)
    tline = np.linspace(0, 3.2 / Om, 100)
    exact = [1 + h * np.sum(np.sinh(Om * t * np.sin(th)) ** 2 / np.sin(th) ** 2 * r) for t in tline]
    tdots = tline[4::8]
    direct = []
    for t in tdots:
        p = law(q, t)
        direct.append(p @ q ** (-np.arange(p.size, dtype=float)))
    ex = np.interp(tdots, tline, exact)
    print("exact q", q, "max relative gap", np.max(np.abs(np.array(direct) / ex - 1)))
    a.semilogy(Om * tline, exact, color=col, label=rf"$q={q:g}$")
    a.semilogy(Om * tdots, direct, "o", color=col, ms=3)
a.semilogy(np.linspace(0, 3.2, 100), np.cosh(np.linspace(0, 3.2, 100)) ** 2, color="k", ls="--", lw=0.8,
           label=r"$\cosh^2\Omega t$")
a.set_xlabel(r"$\Omega t$")
a.set_ylabel(r"$\langle q^{-n(t)}\rangle$")
a.legend(loc="upper left")
ts = np.linspace(0.05, 30, 150)
for q, col, ls in [(0.2, BLUE, "-"), (0.5, GREEN, "-."), (0.8, ORANGE, "--")]:
    lam = -np.log(q)
    V = np.array([moments(q, t)["V"] for t in ts])
    low = np.tanh(np.sqrt(lam) * ts) ** 2 / lam
    up = ts ** 2 * min(1 + lam / 3, 3)
    assert np.all(V >= low - 1e-9) and np.all(V <= up + 1e-9)
    b.loglog(ts, V, color=col, ls=ls, label=rf"$q={q:g}$")
    b.loglog(ts, low, color=col, lw=0.6, ls=":")
b.loglog(ts, ts ** 2, color="k", lw=0.8, ls="--", label=r"$J^2t^2$")
b.set_xlabel(r"$Jt$")
b.set_ylabel(r"$\mathrm{Var}\,n(t)$")
b.set_ylim(2e-3, 2e3)
b.legend(loc="upper left")
fig.tight_layout()
save(fig, "fig_exact.pdf")

# the chain with L sites ---------------------------------------------------------
q, L = 0.5, 120
ev, U = eigh_tridiagonal(np.zeros(L), chain(q, L))
ss = np.linspace(0, 3, 600)
P = np.array([np.abs(U @ (np.exp(-1j * ev * s * L) * U[0])) ** 2 for s in ss]).T
assert np.allclose(P.sum(0), 1)
n = np.arange(L)
fig, ax = plt.subplots(figsize=(6.3, 2.5))
ax.imshow(np.clip(P * L, 0, None), origin="lower", aspect="auto", cmap="Greys",
          norm=PowerNorm(0.5, vmin=0, vmax=8), extent=(0, 3, 0, 1), interpolation="nearest")
c = 2 / np.sqrt(1 - q)
tri = lambda y: np.abs(y - 2 * np.round(y / 2))
ax.plot(ss, tri(c * ss), color=ORANGE, lw=0.9, ls="--", label=r"$\mathrm{tri}(cs_0)$")
ax.plot(ss, (n / L) @ P, color=BLUE, lw=1.2, label=r"$\langle n_L(s_0L)\rangle/L$")
ax.set_xlabel(r"$s_0=t/L$")
ax.set_ylabel(r"$n/L$")
ax.set_ylim(0, 1)
ax.legend(loc="upper right", frameon=True, fontsize=7)
fig.tight_layout()
save(fig, "fig_reflect.pdf")
print("c =", c, "law done", phi(1.0, 1.0))
