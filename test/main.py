"""Interactive reactor sandbox. Run with python test/makeVisual.py."""

from ast import literal_eval
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grid import Grid
from spatial import Sptl
from transient import T6G
from mats import beta, lam

# ==================== USER SETTINGS ====================

# Dimensions (x, y, z), where y is vertical
shape = (2, 2, 2)  # Number of 1 m fuel blocks
subdiv = (5, 5, 5)  # Subdivisions per block
reflected = True  # Include reflector blocks

dt = 1e-4  # Time step (s)
T = 0.1  # End time (s)

# =======================================================

offset = int(reflected)


def build_grid():
    # Fuel (0) surrounded by a reflector shell (2) when reflected
    materials = np.pad(np.zeros(shape, dtype=int), offset, constant_values=2)
    coords = np.indices(materials.shape).reshape(3, -1).T

    grid = Grid((coords, materials.ravel()))
    grid.subdivide(*subdiv)

    return grid


def insert_rods(grid, rods):
    nx, ny, nz = subdiv
    top = shape[1] * ny

    # Subcell indices relative to the fuel origin, split into block and in-block parts
    ix, iy, iz = np.rint((grid.map - offset) * subdiv).astype(int).T
    bx, jx = np.divmod(ix, nx)
    bz, jz = np.divmod(iz, nz)

    # rods in middle fifth of each block in x and z
    rod_zone = (
        (grid.mat == 0)
        & (2 * nx // 5 <= jx)
        & (jx < 3 * nx // 5)
        & (2 * nz // 5 <= jz)
        & (jz < 3 * nz // 5)
    )

    for (x, z), percent in np.ndenumerate(rods):
        depth = int(np.floor(top * percent / 100 + 0.5))
        grid.mat[rod_zone & (bx == x) & (bz == z) & (iy >= top - depth)] = 1

    s = Sptl(grid)
    s.build()
    s.keig()

    return s


def export_transient(solver, tf, folder):
    """Save one VTI per time step and a PVD time-series index."""

    folder.mkdir(parents=True, exist_ok=True)

    s, N = solver.spatial, solver.N
    grid = s.grid

    # Cell order for ImageData: x fastest, z slowest
    order = np.lexsort(grid.map.T)

    img = pv.ImageData(
        dimensions=tuple(grid.N + 1),
        spacing=tuple(grid.h),
        origin=tuple(grid.map.min(axis=0)),
    )
    img.cell_data["Material"] = grid.mat[order].astype(int)

    pvd = ET.Element(
        "VTKFile", type="Collection", version="0.1", byte_order="LittleEndian"
    )
    collection = ET.SubElement(pvd, "Collection")

    def add_field(name, values):
        full = np.full(len(grid.mat), np.nan)
        full[s.activeIDX] = values
        img.cell_data[name] = full[order]

    def save(i, time):
        for g in range(2):
            add_field(f"Flux Group {g}", solver.phi[g * N : (g + 1) * N])

        for j in range(6):
            add_field(f"Precursor Group {j+1}", solver.C[j * N : (j + 1) * N])

        name = f"state_{i:06d}.vti"
        img.save(folder / name)

        ET.SubElement(
            collection, "DataSet", timestep=str(time), group="", part="0", file=name
        )

        print(f"\rTime: {time:.6f} / {tf:.6f} s", end="", flush=True)

    dt = solver.dt
    steps = int(np.ceil(tf / dt - 1e-12))

    save(0, 0.0)

    for i in range(1, steps + 1):
        time = min(i * dt, tf)
        last_dt = time - (i - 1) * dt

        # Shorten the final step if necessary
        if i == steps and not np.isclose(last_dt, dt, rtol=1e-10, atol=0):
            solver.dt = last_dt
            solver.prep()

        solver.step()
        save(i, time)

    print()

    ET.ElementTree(pvd).write(
        folder / "transient.pvd", encoding="utf-8", xml_declaration=True
    )

    return folder / "transient.pvd"


# ==================== BUILD CORE ====================

assert min(shape + subdiv) > 0, "Dimensions must be positive."

assert (
    subdiv[0] % 5 == subdiv[2] % 5 == 0
), "X and Z subdivisions must be multiples of 5."

assert dt > 0 and T > 0, "Time settings must be positive."

grid = build_grid()


# ==================== CONTROL RODS ====================

pairs = list(np.ndindex(shape[0], shape[2]))

print("Available rod coordinates (x, z):", pairs)
print("All rods start fully inserted.")
print("0 = fully out, 100 = fully inserted.")

rods = np.full((shape[0], shape[2]), 100.0)

for x, z in literal_eval(input("Rods to move, e.g. [(0, 0), (1, 1)]: ") or "[]"):
    if (x, z) not in pairs:
        raise ValueError(f"Invalid rod coordinate: {(x, z)}")

    depth = float(input(f"Insertion depth (%) for {(x, z)} [100]: ") or 100)

    if not 0 <= depth <= 100:
        raise ValueError("Insertion must be between 0 and 100%.")

    rods[x, z] = depth


# ==================== SOLVE ====================

s = insert_rods(grid, rods)
print(f"Initial k-effective: {s.k:.8f}")

solver = T6G(s, dt, beta, lam)
solver.initial()

folder = ROOT / "visuals" / "pv" / "sandbox"
i = 1

while folder.exists():
    folder = folder.with_name(f"sandbox_{i}")
    i += 1

print("Open in ParaView:", export_transient(solver, T, folder))
