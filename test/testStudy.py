import numpy as np
from mats import beta,lam
import matplotlib.pyplot as plt

from geom import bare_core,ref_core
from transient import T6G


def testStudy():
    dt = 1e-4
    tf = 0.2
    tRod = 0.02
    


    s = ref_core(shape=(2, 2, 1), subdiv=(5, 10, 5))
    # s.moveRod(0,0,80)
    # s.moveRod(1,1,80)
    # s.moveRod(0,1,80)
    # s.moveRod(1,0,80)
    # s.moveRod(0, 0, 0)
    s.keig()

    print("Initial k:", s.k)

    T = T6G(s, dt, beta, lam)
    T.initial()

    times = np.arange(round(tf / dt) + 1) * dt
    flux = np.zeros((len(times), 2))

    flux[0] = T.phi.reshape(2, -1).sum(axis=1)

    for i in range(1, len(times)):

        if i - 1 == round(tRod / dt):
            s.moveRod(1, 1, 100)
            s.moveRod(0,0,100)
            s.moveRod(0,1,100)
            s.moveRod(1,0,100)
            T.prep()
            print("Rod inserted at:", times[i - 1])

        T.step()

        flux[i] = T.phi.reshape(2, -1).sum(axis=1)
    s.keig()
    print(f'Final k: {s.k}')

    # Normalize relative to initial flux
    flux /= flux[0].copy()

    plt.figure()
    plt.plot(times, flux[:, 0], label="Fast flux")
    plt.plot(times, flux[:, 1], label="Thermal flux")

    plt.axvline(tRod, color="k", linestyle="--",
                label="60% rod insertion")

    plt.xlabel("Time (s)")
    plt.ylabel("Relative flux")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig("visuals/tests/rodStudy.png", dpi=300)
    plt.show()