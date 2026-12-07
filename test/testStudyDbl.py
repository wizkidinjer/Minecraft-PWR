import numpy as np
from mats import beta, lam
import matplotlib.pyplot as plt

from geom import bare_core, ref_core
from transient import T6G
from analytical import T6GExact


def testStudy():
    dt = 1e-5
    tf = .04
    tRod = None
    tRem = None

    s = ref_core(shape=(2, 2, 1), subdiv=(5, 1, 5))
    s.moveRod(1, 1, 0)
    s.moveRod(2, 1, 0)
    s.keig()

    print("Initial k:", s.k)

    T = T6G(s, dt, beta, lam)
    T.initial()
    N = T.N

    def P(phi):
        return np.sum(s.F @ phi)

    P0 = P(T.phi)
    phi0 = T.phi.copy()
    C0 = T.C.copy()

    times = [0.0]
    powers = [1.0]
    inserted = False
    removed = False

    for i in range(1, round(tf / dt) + 1):
        if i % 5 == 0:
            print(i)

        if not inserted and powers[-1] >= 2:
            tRod = times[-1]
            iRod = len(times) - 1

            # Exact solution before rod insertion
            xact1 = T6GExact(T, np.asarray(times), phi0, C0)
            Xpowers1 = np.array([P(f[: 2 * N]) / P0 for f in xact1])

            phiRod = xact1[-1, : 2 * N].copy()
            CRod = xact1[-1, 2 * N :].copy()

            s.moveRod(1, 1, 100)
            s.moveRod(2, 1, 100)

            T.prep()

            inserted = True

            print(f"Rod inserted at: {tRod}")

        elif inserted and not removed and powers[-1] <= 0.6:
            tRem = times[-1]
            iRem = len(times) - 1

            # Exact solution during rod insertion
            xact2 = T6GExact(
                T, np.asarray(times[iRod:]) - tRod, phiRod, CRod
            )
            Xpowers2 = np.array([P(f[: 2 * N]) / P0 for f in xact2])

            phiRem = xact2[-1, : 2 * N].copy()
            CRem = xact2[-1, 2 * N :].copy()

            s.moveRod(1, 1, 0)
            s.moveRod(2, 1, 0)

            T.prep()

            removed = True

            print(f"Rod removed at: {tRem}")

        T.step()
        powers.append(P(T.phi) / P0)
        times.append(i * dt)

    times = np.asarray(times)
    powers = np.asarray(powers)

    # Exact after rod removal
    if removed:
        xact3 = T6GExact(T, times[iRem:] - tRem, phiRem, CRem)
        Xpowers3 = np.array([P(f[: 2 * N]) / P0 for f in xact3])

        Xpowers = np.concatenate(
            (Xpowers1, Xpowers2[1:], Xpowers3[1:])
        )

    # Exact if rods were inserted but not removed
    elif inserted:
        xact2 = T6GExact(T, times[iRod:] - tRod, phiRod, CRod)
        Xpowers2 = np.array([P(f[: 2 * N]) / P0 for f in xact2])

        Xpowers = np.concatenate((Xpowers1, Xpowers2[1:]))

    # Exact if rods never moved
    else:
        xact = T6GExact(T, times, phi0, C0)
        Xpowers = np.array([P(f[: 2 * N]) / P0 for f in xact])

    # Relative BE error
    errors = 100 * (powers - Xpowers) / Xpowers

    s.keig()
    print(f"Final k: {s.k}")
    print(f"Final time: {times[-1]}")
    print(f"Final power: {powers[-1]}")
    print(f"Maximum BE error: {errors.max()}%")

    # Plot power and BE error
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()

    ax1.plot(times, powers, label="Backward Euler")
    ax1.plot(times, Xpowers, "--", label="Exact")

    ax2.plot(times, errors, color="red", label="BE error")

    if inserted:
        ax1.axvline(
            tRod, color="k", linestyle="--", label="100% rod insertion"
        )

    if removed:
        ax1.axvline(
            tRem, color="k", linestyle="-.", label="100% rod removal"
        )

    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Relative power")
    ax2.set_ylabel("Relative BE error (%)", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    # M = 500

    # ax1.plot(
    #     times,
    #     Xpowers +   M*(powers - Xpowers),linewidth=2,
    #     color="purple",
    #     label=f"BE deviation magnified {M}x",
    # )

    # ax1.set_yscale("log")
    ax1.grid()

    # Align zero error with relative power of 1
    ymin, ymax = ax1.get_ylim()

    # Ensure power limits encompass 1
    ymin = min(ymin, 0.99)
    ymax = max(ymax, 1.01)
    ax1.set_ylim(ymin, ymax)

    # Scale error axis to match relative power axis
    scale = 1.1 * max(
        abs(min(errors.min(), 0)) / (1 - ymin),
        max(errors.max(), 0) / (ymax - 1),
        1e-12,
    )

    ax2.set_ylim((ymin - 1) * scale, (ymax - 1) * scale)

    # ax1.axhline(1, color="gray", linestyle=":", alpha=0.6)
    # ax2.axvline(
    #     times[errors[2000:].argmin() + 2000],
    #     color="green",
    #     linestyle=":",
    #     label=f"Min. Error = {errors[2000:].min():.4f}%",
    # )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2)

    plt.tight_layout()
    plt.savefig("visuals/tests/rodStudy.png", dpi=300)
    plt.show()