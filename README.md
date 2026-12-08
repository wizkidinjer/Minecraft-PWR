# Minecraft-PWR

### Three-Dimensional Transient Reactor Physics Simulation in Minecraft

**A Python-based reactor physics framework for translating Minecraft block geometries into spatially discretized nuclear reactor models.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Array%20Computing-013243?logo=numpy&logoColor=white)
![ParaView](https://img.shields.io/badge/ParaView-3D%20Visualization-0099CC)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

---

<p align="center">
  <img src="visuals/pv3d2.png" alt="Three-dimensional reactor geometry" width="750">
  <img src="visuals/1DCellFluxThermal.png" alt="Thermal neutron flux distribution" width="750">
</p>

---

## Overview

**Minecraft-PWR** is a three-dimensional reactor physics simulation framework designed to model a pressurized water reactor (PWR) constructed for Minecraft.

The framework translates block coordinates and material assignments into a structured Cartesian mesh and solves the two-group neutron diffusion equations. It supports steady-state neutron flux distributions, multiplication factor calculations, six-group delayed neutron precursor dynamics and time-dependent reactor behavior, including prescribed control rod movements.

The reactor model is based on the **IAEA two-energy-group PWR benchmark**, with material cross sections and reactor configurations informed by the benchmark literature.

The long-term objective is to couple the numerical solver directly to Minecraft so that changes in reactor geometry, material placement, and control rod configurations are reflected in the simulated reactor state.

### Numerical Framework

| Component | Method |
|---|---|
| Geometry | 2D/3D Cartesian block representation |
| Boundary Condition | Robin (Zero-boundary or vacuum)
| Spatial discretization | Cell-centered finite volume method (FVM) |
| Energy discretization | Two-group neutron diffusion |
| Steady-state solution | Eigenvalue power iteration |
| Time integration | Implicit Backward Euler |
| Delayed neutron treatment | Six precursor groups |
| Material properties | Multigroup macroscopic cross sections |
| Spatial indexing | Flattened Cartesian arrays (X–Z–Y ordering) |
| Linear algebra | NumPy and SciPy sparse matrices |
| Temporal verification | Matrix-exponential reference solutions |
| Visualization | Matplotlib and ParaView / VTK ImageData |

> **Development status:** The standalone spatial and transient neutronics solvers are provided. Live Minecraft integration is in development.

---

## Project Architecture

The codebase separates geometry construction, nuclear material definitions, spatial discretization, transient integration, and numerical verification into independent modules.

```text
Minecraft-PWR/
├── src/
│   ├── grid.py          # Cartesian mesh construction, indexing, subdivision, export
│   ├── mats.py          # Nuclear cross sections and delayed neutron data
│   ├── spatial.py       # Multigroup finite volume operators and eigenvalue solver
│   ├── transient.py     # Coupled flux and precursor Backward Euler solver
│   └── intake.py        # Minecraft geometry input interface
├── test/
│   ├── analytical.py    # Analytical and matrix-exponential reference solutions

├── docs/                # Documentation and benchmark references
├── visuals/             # Visualization and generated output assets
│   └── tests/           # Verification and transient study plots
└── README.md
```

<!-- ### Modules

| Module | Responsibility |
|---|---|
| `grid.py` | Converts block coordinates and material IDs into a structured, subdivided Cartesian mesh. |
| `geom.py` | Provides reusable bare and reflected reactor configurations. |
| `mats.py` | Defines two-group diffusion coefficients, cross sections, fission spectra, delayed neutron fractions, and precursor decay constants. |
| `spatial.py` | Assembles sparse leakage, removal, scattering, and fission operators and calculates the steady-state flux and effective multiplication factor. |
| `transient.py` | Advances the coupled neutron flux and six-group precursor state using Backward Euler. Updates the transient operators following control rod movement. |
| `analytical.py` | Provides reference solutions for numerical verification. | -->


<!-- ### Computational Workflow

```text
Block Coordinates + Material IDs
                │
                ▼
       Geometry and Grid
                │
                ▼
      Cartesian Subdivision
                │
                ▼
     Spatial FVM Assembly ◄── Nuclear Material Data
                │
                ▼
      Steady-State Eigenvalue Solver
                │
                ▼
     Flux and Precursor Initialization
                │
                ▼
      Backward Euler Time Integration ◄── Prescribed Rod Movements
                │
                ├── Analytical Reference / Error Analysis
                │
                ▼
      Flux, Relative Power, and Precursor Histories
                │
                ▼
          Visualization
``` -->

---

## Installation and Usage

### Requirements

- Python 3.10 or newer
- NumPy — array operations and material data processing
- SciPy — sparse matrix assembly, linear solvers, and matrix-exponential reference calculations
- Matplotlib — numerical results and verification plots
- PyVista — VTK mesh and solution export
- pytest — test discovery and execution
- ParaView — interactive visualization of exported VTI files

Minecraft is not required to run the standalone numerical tests.

### Environment Setup

From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install numpy scipy matplotlib pyvista sympy pytest
```

### Running the Tests

Run the tests from the repository root so that relative output paths resolve correctly. Add `src/` to the Python import path and create the plot output directory if necessary.

To list the tests discovered by pytest:

```bash
python -m pytest --collect-only -q
```

To execute a particular test function or subset by name:

```bash
python -m pytest .\path\to\testFile.py -s -v
```

The `-s` option displays printed iteration progress and diagnostic information. Tests that call `plt.show()` may require closing the plot window before execution continues.

Pytest discovers tests in files named `test_*.py` or `*_test.py` by default. The included `pytest.ini` file also specifies `test*.py` for the files included in the codebase.



<!-- ### Test Outputs

Depending on the selected test, the numerical studies may report or generate:

- Effective multiplication factor and steady-state neutron flux distributions.
- Spatial discretization and mesh convergence errors.
- Transient power and delayed neutron precursor histories.
- Comparisons between Backward Euler and matrix-exponential reference solutions.
- Temporal convergence and relative error plots.
- Prescribed control rod insertion and removal studies. -->

Generated study plots are written to `visuals/tests/` where configured by the individual test. Exported VTK ImageData (`.vti`) files can be opened in ParaView for three-dimensional inspection.

# Reproducing plots in the report
- Figure 2 is reproduced by running `testSpatial.py` with pytest
- Figure 3 is reproduced by running `testTConv.py` with pytest
- Figure 5 and Figure 6 are reproducible by modifying `tf` on line 12 on `testStudy.py` and swapping lines 16-17 and 51-52
- Figure 7 is reproducible by running `testStudyDbl.py` with pytest 

# Usage
`main.py` is the main sandbox file to test the behavior of the reactor. It will product `.vti` files of the transient state initialized by the user. 

---

## Development Roadmap

- [x] Define two-group nuclear material data structures.
- [x] Implement 2D and 3D block-coordinate input.
- [x] Create padded Cartesian domains and consistent material indexing.
- [x] Implement uniform Cartesian spatial subdivision.
- [x] Propagate material assignments to subdivided cells.
- [x] Implement VTK/ParaView mesh export.
- [x] Implement boundary-condition treatment.
- [x] Assemble cell-centered finite-volume diffusion operators.
- [x] Implement the coupled two-group steady-state solver.
- [x] Implement eigenvalue calculations for the effective multiplication factor.
- [x] Implement six delayed neutron precursor groups.
- [x] Implement Backward Euler transient integration.
- [x] Implement prescribed control rod insertion and removal in the numerical model.
- [x] Implement analytical and benchmark-based verification studies.
- [x] Verify transient solution convergence.
- [x] Export spatial neutron flux and power distributions to ParaView.
- [ ] Develop Minecraft block-face and control rod interfaces.
- [ ] Integrate reactor state updates with Minecraft simulation ticks.

Items marked complete refer to initial implementations and may require additional testing and refinement.

---

## Benchmark and Verification

The reactor physics reference is the IAEA two-group PWR benchmark, with cross-section data and configurations drawn from the benchmark literature available in the repository.

The verification framework includes analytical diffusion solutions, spatial mesh convergence studies, benchmark eigenvalue comparisons, and independently calculated transient reference solutions.

Spatial verification assesses the finite-volume solution and its convergence with mesh refinement. Temporal verification compares Backward Euler integration against matrix-exponential solutions of the spatially discretized flux-precursor system for fixed operator intervals. Prescribed rod movement studies evaluate the numerical response to changes in material properties and the propagation of temporal error across successive reactor configurations.

Agreement with these reference solutions establishes numerical verification for the cases studied; it does not independently establish physical validation or accuracy for arbitrary reactor configurations.

The benchmark reference document is available in the repository's `docs/` directory.

---

## Contributing

Minecraft-PWR is an academic and experimental scientific computing project. Contributions involving reactor physics, numerical methods, Python optimization, verification, and Minecraft integration are welcome.

---

**Minecraft-PWR**  
*inji*
