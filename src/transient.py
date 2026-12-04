"""solves the time-dependent backward-euler spatial transient.
responds to rod movements in the reactor and how they modify xs"""

from spatial import Sptl
import numpy as np
import scipy.sparse as ss
from scipy.sparse.linalg import splu
import matplotlib.pyplot as plt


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
