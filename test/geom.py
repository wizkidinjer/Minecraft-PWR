import numpy as np
from grid import Grid
from spatial import Sptl


def homogeneous(shape=(2, 2, 2), mat=0, subdiv=4):
    dim = len(shape)

    coords = np.indices(shape).reshape(dim, -1).T
    mats = np.full(len(coords), mat)
    # print(mats)
    # mats[len(coords)//2:]=1
    
    G = Grid((coords, mats))
    if np.isscalar(subdiv):
        G.subdivide(*([subdiv] * dim))
    else:
        G.subdivide(*subdiv)
    # print(G.mat)

    return G


def bare_core(shape=(2, 2, 2), mat=0, subdiv=4, alfa=0):
    G = homogeneous(shape, mat, subdiv)

    s = Sptl(G)
    s.build(alfa)
    s.keig()

    return s


def ref_core(shape=(2, 2, 2), mat=0, subdiv=4, alfa=0):
    """bare_core() but adds reflector blocks around the outside"""
    dim = len(shape)

    # Surround fuel with one block of reflector
    materials = np.full(tuple(n + 2 for n in shape), 2)
    materials[(slice(1, -1),) * dim] = mat

    coords = np.indices(materials.shape).reshape(dim, -1).T
    mats = materials[tuple(coords.T)]

    G = Grid((coords, mats))
    G.subdivide(*([subdiv] * dim if np.isscalar(subdiv) else subdiv))

    s = Sptl(G)
    s.build(alfa)
    s.keig()

    return s


def myCore(subdiv=4,alfa=0):
    mat = np.ones((5, 6, 5), dtype=int)
    mat[1:-1, 1:-1, 1:-1] = 0

    coords = np.indices(mat.shape).reshape(3, -1).T
    materials = mat[tuple(coords.T)]
    G=Grid((coords,materials))
    G.subdivide(*([subdiv]*3))
    s=Sptl(G)
    s.build(alfa)
    s.keig()
    return s