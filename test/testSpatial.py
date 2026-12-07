import numpy as np
import matplotlib.pyplot as plt

from geom import bare_core
from analytical import spatialExact


def convergence():
    """runs spatialExact() comparison to find k errors and phi errors"""
    hs, kes, phies, Ns = [], [], [], []

    for n in [1, 2, 4, 8]:
        s = bare_core(shape=(2, 2, 2), subdiv=n)  # make 4 cores

        ke, phie, h, N = spatialExact(s, s.k, 0)
        # get errors from true k

        hs.append(h)

        kes.append(ke)
        phies.append(phie)
        Ns.append(N)

    return np.array(hs), np.array(kes), np.array(phies), np.array(Ns)


def plot_convergence(hs, kes, phies):
    """plots the convergence on loglog"""
    plt.figure()

    plt.loglog(hs, kes, "o-", label="Numerical k")
    plt.loglog(hs, kes[-1] / 10 * (hs / hs[-1]) ** 2, "k--", label="Second order")
    plt.loglog(hs, phies, "o-", label="Numerical PHI")

    plt.xlabel("h (cm)")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()

    plt.savefig("visuals/tests/spatialConv.png", dpi=300)
    # plt.show()


def testSpatialConvergence():
    """prints the convergence vals and order"""
    print()
    hs, kes, phies, Ns = convergence()

    korder = np.log(kes[:-1] / kes[1:]) / np.log(hs[:-1] / hs[1:])

    phiorder = np.log(phies[:-1] / phies[1:]) / np.log(hs[:-1] / hs[1:])

    for i in range(len(hs)):
        print(hs[i], kes[i], phies[i])

    print("Observed k order:", korder)
    print("Observed phi order:", phiorder)

    plot_convergence(hs, kes, phies)

    assert korder[-1] > 1.8
    assert phiorder[-1] > 1.8


if __name__ == "__main__":
    testSpatialConvergence()
