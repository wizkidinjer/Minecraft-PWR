"""tester for the 6 group transient. since there is no feedback it grows or decays
for now"""

import numpy as np
import matplotlib.pyplot as plt

from geom import bare_core, myCore
from transient import T6GFull


def vis_transient():
    """visualize transient solutions with various dt"""
    print()
    s = bare_core(shape=(1, 1, 1), mat=0, subdiv=4)
    # s=myCore()
    ############# 5 1 5 is delayed supercrit situation
    print(f'k= {s.k}')

    N = len(s.active)

    # 6g params
    beta = np.array([0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273])
    lam = np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01])
    if s.k>(1-np.sum(beta)) and s.k<(1+np.sum(beta)):
        print("DELAYED SUPER/SUB")

    def flux_metrics(phi):
        total = phi[:N] + phi[N:]
        return total.mean(), total.max()

    def simulate(dt, tmax,itmax=10000):
        T = T6GFull(s, dt, beta, lam)
        T.initial()

        avg0, peak0 = flux_metrics(T.phi)

        times = [0.0]
        avg = [1.0]
        peak = [1.0]

        for i in range(1, int(tmax / dt) + 1):
            if i% 500 == 0:
                print(f'it {i}')
                
            phi, C = T.step()

            a, p = flux_metrics(phi)

            times.append(i * dt)
            avg.append(a / avg0)
            peak.append(p / peak0)

            if avg[-1] <= 0.01  or i==itmax:
                break

        return times, avg, peak

    fig, ax = plt.subplots(figsize=(9, 5))

    for dt in [1e-3,1e-4]:
        times, avg, peak = simulate(dt, tmax=5)

        (line,) = ax.plot(times, avg, label=f"Avg dt={dt:.0e}")

        ax.plot(times, peak, "--", color=line.get_color(), label=f"Peak dt={dt:.0e}")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized neutron flux")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    plt.show()
    

if __name__ == "__main__":
    vis_transient()
