"""Compare the exact late-time slope and offset (J = 1) with the small-lambda series of arXiv:2606.20220,
eqs. (1.18)-(1.20), whose time variable J t equals sqrt(lambda) t here."""
from mpmath import mp, mpf, exp, sqrt, tanh, log, pi, nsum

mp.dps = 50


def v_series(q):
    S = 1
    for m in range(1, 400):
        term = (-1) ** (m + 1) * q ** (mpf(m * (m - 1)) / 2) * (1 + q ** m) / (4 * m * m - 1)
        S += term
    return 4 / (pi * sqrt(1 - q)) * S


def C_series(q):
    return 1 + sum((-1) ** (m - 1) * q ** (mpf(m * (m + 1)) / 2) * (1 + q ** m) / (1 - q ** m) for m in range(1, 400))


for lam in [mpf("1"), mpf("0.5"), mpf("0.25"), mpf("0.1")]:
    q = exp(-lam)
    pert = 2 / lam * exp(lam / 8) * sqrt((lam / 4) / tanh(lam / 4)) * sqrt(lam)
    nonpert = -2 * sqrt(2) / pi ** mpf("3.5") * lam ** mpf("1.5") * exp(-pi ** 2 / (2 * lam)) * sqrt(lam)
    A0 = -2 * log(2) / lam - mpf(1) / 4 - 7 * lam / 96 - lam ** 2 / 64 - 211 * lam ** 3 / 46080 - 7 * lam ** 4 / 3072
    v = v_series(q)
    C = C_series(q)
    print("lambda", lam, "v", mp.nstr(v, 14), "v - pert", mp.nstr(v - pert, 5), "nonpert term", mp.nstr(nonpert, 5))
    print("    C", mp.nstr(C, 14), "C + A0", mp.nstr(C + A0, 5))
