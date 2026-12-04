import numpy as np
from grid import Grid
from spatial import Sptl


def homogeneous(shape=(2, 2, 2), mat=0, subdiv=4):
    dim = len(shape)

    coords = np.indices(shape).reshape(dim, -1).T
    mats = np.full(len(coords), mat)

    G = Grid((coords, mats))
    G.subdivide(*([subdiv] * dim))

    return G


def bare_core(shape=(2, 2, 2), mat=0, subdiv=4, alfa=0):
    G = homogeneous(shape, mat, subdiv)

    s = Sptl(G)
    s.build(alfa)
    s.keig()

    return s