import numpy as np
import matplotlib.pyplot as plt

from geom import bare_core
from analytical import spatialExact


def convergence(dim=3):
    hs, errors, Ns = [], [], []

    for n in [1, 2, 4, 8]:
        s = bare_core(shape=(2,) * dim, subdiv=n)

        error, h, N = spatialExact(s, s.k, 0)

        hs.append(h)
        errors.append(error)
        Ns.append(N)

    return np.array(hs), np.array(errors), np.array(Ns)


def plot_convergence():
    hs, errors, Ns = convergence(3)

    plt.loglog(hs, errors, "o-", label="Numerical")

    plt.loglog(hs, errors[-1] * (hs / hs[-1]) ** 2, "k--", label="Second order")

    plt.xlabel("h (cm)")
    plt.ylabel("Error")
    plt.legend()
    plt.grid()
    plt.show()


def testSpatialConvergence():
    hs, errors, Ns = convergence(3)

    order = np.log(errors[:-1] / errors[1:]) / np.log(
        hs[:-1] / hs[1:]
    )

    print("Observed order:", order)

    assert order[-1] > 1.8

if __name__ == "__main__":  # only runs if i run thsi file not import
    plot_convergence()
