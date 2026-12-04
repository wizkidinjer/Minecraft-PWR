import numpy as np
from mats import M
import scipy.sparse as ss
from scipy.sparse.linalg import expm_multiply


def spatialExact(s, k_n, homomat):
    mat = M[homomat]

    coords = s.grid.map[s.activeIDX]

    h = s.h
    L = np.ptp(coords, axis=0) * 100 + h

    B2 = np.sum((np.pi / L)**2)

    D = np.asarray(mat.D)
    rem = np.asarray(mat.rem)
    f = np.asarray(mat.f)

    removal = D * B2 + rem

    k_exact = (
        f[0] + f[1] * mat.s[0][1] / removal[1]
    ) / removal[0]

    error = abs(k_exact - k_n)

    return error, np.max(h), len(coords)


def transientExact(s, times, phi0, v=(1.4e9, 2.2e5)):
    N = len(s.active)

    mass = s.V * np.repeat(1 / np.asarray(v), N)

    A = ss.diags(1 / mass) @ (s.F - s.L)

    return expm_multiply(A, phi0, start=times[0], stop=times[-1], num=len(times))
