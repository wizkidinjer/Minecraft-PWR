import numpy as np
import matplotlib.pyplot as plt

from geometry import bare_core
from analytical import spatial_exact


def convergence(dim=3):
    hs, errors, Ns = [], [], []

    for n in [1, 2, 4, 8]:
        s = bare_core(shape=(2,) * dim, subdiv=n)

        error, h, N = spatial_exact(s, s.phi, 0)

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


if __name__ == "__main__":  # only runs if i run thsi file not import
    plot_convergence()
