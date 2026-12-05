"""solves the time-dependent backward-euler spatial transient.
responds to rod movements in the reactor and how they modify xs"""

from spatial import Sptl
import numpy as np
import scipy.sparse as ss
from scipy.sparse.linalg import splu


class Transient:
    def __init__(self, spatial, dt, v=np.array([1.4e9, 2.2e5])):
        self.spatial = spatial
        self.dt = dt
        self.v = v

        self.invv = ss.diags(
            self.spatial.V * np.repeat(1 / np.asarray(self.v), len(self.spatial.active))
        ).tocsc()
        # sparse diag matrix of 1/velocity. only 2 velocities

    def prep(self):
        self.c = self.invv.diagonal() / self.dt
        A = (ss.diags(self.c) + self.spatial.L - self.spatial.F).tocsc()
        self.lu = splu(A)

    def step(self):
        self.phi = self.lu.solve(self.c * self.phi)
        return self.phi

    def run(self, howlong, phi0):
        self.phi = phi0.copy()
        self.prep()

        times = np.arange(0, howlong, self.dt)
        hist = np.empty((len(times), len(phi0)))
        hist[0] = self.phi
        for i in range(1, len(times)):
            hist[i] = self.step()

        return times, hist



class T6GFull(Transient):
    """monolithic 8N x 8N backward Euler, six precursor families"""
    def __init__(self, spatial, dt, beta, lam, v=(1.4e9, 2.2e5)):
        super().__init__(spatial, dt, v) # gives dt, M,v
        self.M=self.invv
        self.N = len(spatial.active)
        self.beta = np.asarray(beta, float)
        self.lam = np.asarray(lam, float)
        
    def operators(self):
        """builds the operator D P Lambda from cross sections"""
        s, N = self.spatial, self.N
        IN = ss.identity(N, format="csr")
        X = ss.vstack([ss.diags(s.V * s.chi[:, 0]), 
                       ss.diags(s.V * s.chi[:, 1])]) # 2n x n (emit)
        R = ss.hstack([ss.diags(s.f[:, 0]),ss.diags(s.f[:, 1])]) # N x 2N collect
        
        self.D = X @ ss.kron(self.lam[None, :], IN) # 2x6
        self.P = ss.kron(self.beta[:, None], IN) @ R # 6 x2

        self.Lam = ss.kron(ss.diags(self.lam), IN) #6x6
    def prep(self):
        self.operators()
        s, N, dt = self.spatial, self.N, self.dt
        b = self.beta.sum()
        Aphi = self.invv / dt + s.L - (1 - b) * s.F # top-left
        T = ss.identity(6 * N) / dt + self.Lam # bottom right
        A = ss.bmat([[Aphi, -self.D],
        [-self.P, T ]], format="csc") # looks like 5
        self.lu = splu(A)