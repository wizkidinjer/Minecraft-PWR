import numpy as np
import matplotlib.pyplot as plt

from geom import bare_core
from analytical import T6GExact
from transient import T6G

beta = np.array([0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273])
lam = np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01])


def convergence():
    """solves temporal error with exact from T6GExact() and T6G()"""
    dts = 1e-6 * 2.0 ** np.arange(5)
    errors = []

    tf = 1.6e-3
    s = bare_core(shape=(2, 2, 2), subdiv=2)

    for dt in dts:
        T = T6G(s, dt, beta, lam)
        T.initial()

        exact = T6GExact(T, [0, tf], T.phi, T.C)[-1]
        # -1 is final time

        for k in range(round(tf / dt)):
            T.step()

        numerical = np.concatenate([T.phi, T.C])

        error = np.linalg.norm(numerical - exact)
        error /= np.linalg.norm(exact)

        errors.append(error)

    return dts, np.array(errors)


def plot_convergence(dts, errors):
    """plots the loglog temportal convergence"""
    plt.figure()

    plt.loglog(dts, errors, "o-", label="Numerical")
    plt.loglog(dts, errors[-1] * 2(dts / dts[-1]), "k--", label="First order")

    plt.xlabel("dt (s)")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()

    plt.savefig("visuals/tests/temporalConv.png", dpi=300)
    # plt.show()


def testTemporalConvergence():
    """prints convergence rates and values"""
    print()
    dts, errors = convergence()

    order = np.log(errors[:-1] / errors[1:]) / np.log(dts[:-1] / dts[1:])

    for k in range(len(errors)):
        print(dts[k], "   ", errors[k])

    print("Observed order:", order)

    plot_convergence(dts, errors)

    assert order[0] > 0.9


if __name__ == "__main__":
    testTemporalConvergence()
