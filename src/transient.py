"""solves the time-dependent backward-euler spatial transient.
responds to rod movements in the reactor and how they modify xs"""

from spatial import Sptl
import numpy as np
import scipy.sparse as ss
from scipy.sparse.linalg import splu


# class Transient:
#     def __init__(self, spatial, dt, v=np.array([1.4e9, 2.2e5])):
#         self.spatial = spatial
#         self.dt = dt
#         self.v = v

#         self.M = ss.diags(
#             self.spatial.V * np.repeat(1 / np.asarray(self.v), len(self.spatial.active))
#         ).tocsc()
#         # sparse diag matrix of 1/velocity. only 2 velocities

#     def prep(self):
#         self.c = self.M.diagonal() / self.dt
#         A = (ss.diags(self.c) + self.spatial.L - self.spatial.F).tocsc()
#         self.lu = splu(A)

#     def step(self):
#         self.phi = self.lu.solve(self.c * self.phi)
#         return self.phi

#     def run(self, howlong, phi0):
#         self.phi = phi0.copy()
#         self.prep()

#         times = np.arange(0, howlong, self.dt)
#         hist = np.empty((len(times), len(phi0)))
#         hist[0] = self.phi
#         for i in range(1, len(times)):
#             hist[i] = self.step()

#         return times, hist

#did not have groups


class T6G(Transient):
    """monolithic 8N x 8N backward Euler, six precursor families"""

    def __init__(self, spatial, dt, beta, lam, v=(1.4e9, 2.2e5)):
        super().__init__(spatial, dt, v)  # gives dt, M,v
        self.phi = self.spatial.phi.copy()
        self.N = len(spatial.active)
        self.beta = np.asarray(beta, float)
        self.lam = np.asarray(lam, float)

    def operators(self):
        """builds the operator D P Lambda from cross sections"""
        s, N = self.spatial, self.N
        IN = ss.identity(N, format="csr")
        X = s.V * s.chi[0, :].reshape(2, 1)

        R = ss.hstack([ss.diags(s.f[:, 0]), ss.diags(s.f[:, 1])])  # N x 2N collect

        self.D = ss.kron(X @ self.lam.reshape(1, 6), IN)  # 2nx6n
        self.P = ss.kron(self.beta.reshape(6, 1), R)  # 6n 2n

        self.Lam = ss.kron(ss.diags(self.lam), IN)  # 6nx6n

    def prep(self):
        """builds the concatenation of Phi and C equations"""
        self.operators()
        s, N, dt = self.spatial, self.N, self.dt
        b = self.beta.sum()

        Mphi = self.M / dt + s.L - (1 - b) * s.F  # top-left
        T = ss.identity(6 * N) / dt + self.Lam  # bottom right
        A = ss.bmat(
            [[Mphi, -self.D], [-self.P, T]], format="csc"
        )  # shoutout this function
        self.lu = splu(
            A,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options=dict(SymmetricMode=True),
        )  # modifications to solve speed, this is AIsuggeton

    def initial(self):
        """meant to solve for initial precursor
        would put in prep() but if i move a rod i think that would be problem"""
        self.prep()
        self.C = (self.P @ self.phi) / self.Lam.diagonal()

    def step(self):
        """one backward euler step"""
        N, dt = self.N, self.dt
        rhs = np.concatenate([self.M @ self.phi / dt, self.C / dt])

        y = self.lu.solve(rhs)
        self.phi = y[: 2 * N]
        self.C = y[2 * N :]
        return self.phi, self.C
