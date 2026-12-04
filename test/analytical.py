import numpy as np
from mats import M
import scipy.sparse as ss
from scipy.sparse.linalg import expm_multiply


def spatialExact(s, phi_n, homomat, alfa=0):
    D = M[homomat].D[0]

    coords = s.grid.map[s.activeIDX]

    h = s.h
    L = np.ptp(coords, axis=0) * 100 + h
    x = (coords - coords.min(axis=0)) * 100 + h / 2

    B = np.pi / (L + alfa * 2 * D)

    exact = np.prod(np.cos(B * (x - L / 2)), axis=1)
    exact /= np.linalg.norm(exact)

    N = len(coords)
    numerical = phi_n[:N]
    numerical = numerical / np.linalg.norm(numerical)

    error = np.linalg.norm(exact - numerical)

    return error, np.max(h), N


def transientExact(s, times, phi0, v=(1.4e9, 2.2e5)):
    N = len(s.active)

    mass = s.V * np.repeat(1 / np.asarray(v), N)

    A = ss.diags(1 / mass) @ (s.F - s.L)

    return expm_multiply(A, phi0, start=times[0], stop=times[-1], num=len(times))
