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


class Transient6G(Transient):
    """Six delayed precursor groups with backward Euler
    built off Transient()"""

    def __init__(self, spatial: Sptl, dt, beta, lam, v=(1.4e9, 2.2e5)):
        super().__init__(spatial, dt, v)  # creates same vars as Transient

        self.N = len(spatial.active)
        self.G = spatial.G

        self.beta = np.asarray(beta, dtype=float)
        self.lam = np.asarray(lam, dtype=float)
        self.q = np.zeros((6, self.N)) #if source later
        self.phi = np.zeros(self.G * self.N)

    def production(self, phi):
        """Integrated fission neutron production per cell."""
        return self.spatial.V * np.sum(
            self.spatial.f * phi.reshape(self.G, self.N).T, axis=1
        )

    def birth(self, source):
        """Distribute a cell source into energy groups."""
        return (self.spatial.chi * source[:, None]).T.ravel()

    def prep(self):
        """Construct and factorize the reduced BE system."""

        self.c = self.invv.diagonal() / self.dt

        self.denom = 1 + self.dt * self.lam

        self.a = 1 - np.sum(self.beta / self.denom)

        A = (ss.diags(self.c) + self.spatial.L - self.a * self.spatial.F).tocsc()

        self.lu = splu(A)

    def step(self, source=None):
        """Advance flux and precursor inventories."""

        delayed = (self.lam / self.denom) @ self.q

        rhs = self.c * self.phi + self.birth(delayed)

        if source is not None:
            rhs += source

        self.phi = self.lu.solve(rhs)

        p = self.production(self.phi)

        self.q = (self.q + self.dt * self.beta[:, None] * p) / self.denom[:, None]

        return self.phi, self.q

    def run(self, howlong, phi0, q0=None, source=None):

        self.phi = np.asarray(phi0, dtype=float).copy()

        if q0 is None:
            p = self.production(self.phi)
            self.q = (self.beta / self.lam)[:, None] * p
        else:
            self.q = np.asarray(q0, dtype=float).copy()

        self.prep()

        nsteps = int(round(howlong / self.dt))
        times = np.arange(nsteps + 1) * self.dt

        hist = np.empty((len(times), self.G * self.N))
        qhist = np.empty((len(times), 6, self.N))

        hist[0] = self.phi
        qhist[0] = self.q

        for i in range(1, len(times)):
            hist[i], qhist[i] = self.step(source)

        return times, hist, qhist
