import numpy as np
from mats import M
import scipy.sparse as ss
from scipy.sparse.linalg import expm_multiply


def spatialExact(s, k_n, homomat):
    """exact solution for zero flux boundary cube"""
    mat = M[homomat]

    coords = s.grid.map[s.activeIDX] * 100

    h = s.h
    L = np.ptp(coords, axis=0) + h  # cube dims

    B2 = np.sum((np.pi / L) ** 2)
    # analytical buckling for leakge
    D = np.asarray(mat.D)
    rem = np.asarray(mat.rem)
    f = np.asarray(mat.f)

    removal = D * B2 + rem
    ratio = mat.s[0][1] / removal[1]
    # scattering ratio

    k_exact = (f[0] + f[1] * mat.s[0][1] / removal[1]) / removal[0]
    # analytrical k to compare

    ctrcoord = coords - (coords.max(axis=0) + coords.min(axis=0)) / 2
    # center the coords for analy flux sol
    kerror = abs(k_exact - k_n)

    cosine = np.prod(np.cos(np.pi * ctrcoord / L), axis=1)
    # does the cosine on each i/L_i cosine and multiplies

    exact = np.array([cosine, ratio * cosine])
    exact /= exact[0].max()

    numerical = s.phi.reshape(2, -1).copy()
    numerical /= numerical[0].max()
    # exact flux ratios
    phierror = np.linalg.norm(numerical - exact) / np.linalg.norm(exact)

    return kerror, phierror, np.max(h), len(coords)


def T6GExact(T, times, phi0, C0):
    T.operators()
    # get info from 6g

    s = T.spatial
    N = T.N
    b = T.beta.sum()

    Minv = ss.diags(1 / T.M.diagonal())
    # technically not an inverse ! is diagonal so it doesnt count

    A = ss.bmat(
        [[Minv @ ((1 - b) * s.F - s.L), Minv @ T.D], [T.P, -T.Lam]], format="csr"
    )  # analy from paper

    y0 = np.concatenate([phi0, C0])

    # return expm_multiply(A, y0, start=times[0], stop=times[-1], num=len(times))
    #
    # radau 5th order, essentially exact in comparison. way faster and can actually run
    from scipy.integrate import solve_ivp

    sol = solve_ivp(
        lambda t, y: A @ y,
        (times[0], times[-1]),
        y0,
        method="Radau",
        jac=A,
        t_eval=times,
        rtol=1e-10,
        atol=1e-12,
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    return sol.y.T
