import numpy as np
import matplotlib.pyplot as plt

from geom import bare_core
from analytical import spatialExact


def convergence():
    """runs spatialExact() comparison to find k errors and phi errors"""
    hs, kes, phies, Ns = [], [], [], []

    for n in [1, 2, 4, 8, 16]:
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
    """Prints the convergence vals and order"""
    hs, kes, phies, Ns = convergence()

    korder = np.log(kes[:-1] / kes[1:]) / np.log(hs[:-1] / hs[1:])
    phiorder = np.log(phies[:-1] / phies[1:]) / np.log(hs[:-1] / hs[1:])

    for label, errors, order in [
        ("Eigenvalue Convergence", kes, korder),
        ("Flux Convergence", phies, phiorder),
    ]:
        print(f"\n{label:^68}")
        print("=" * 68)
        print(
            f"{'h (cm)':>12} {'N':>10} {'Error':>16} {'Error/Prev':>14} {'Order':>12}"
        )
        print("-" * 68)

        for i in range(len(hs)):
            ratio = f"{errors[i] / errors[i-1]:.5f}" if i > 0 else "-"
            p = f"{order[i-1]:.5f}" if i > 0 else "-"

            print(f"{hs[i]:>12.4f} {Ns[i]:>10d} {errors[i]:>16.6e} {ratio:>14} {p:>12}")

        print("=" * 68)

    plot_convergence(hs, kes, phies)

    assert korder[-1] > 1.8
    assert phiorder[-1] > 1.8


if __name__ == "__main__":
    testSpatialConvergence()
