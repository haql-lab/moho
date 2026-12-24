# Moho — Gravity & Magnetic Potential-Fields Inversion Toolkit

**Moho** is a Python framework for potential-fields geophysics: forward modeling, regularized inversion, grid processing, and visualization of gravity and magnetic data. Named after the Mohorovicic discontinuity — the boundary between Earth's crust and mantle.

---

## Features

- **3D Gravity Forward Modeling** — Rectangular prism formulation (Plouff, 1976; Nagy et al., 2000). Compute vertical gravity anomalies of arbitrary 3D density distributions.
- **Magnetic Forward Modeling** — Total-field magnetic anomaly from magnetized prisms.
- **Regularized Inversion** — Damped least-squares with Tikhonov regularization and first-order smoothness constraints. Handles noisy data, bounds, and reference models.
- **Grid Processing** — Upward continuation and vertical derivatives via FFT.
- **Visualization** — Gravity and magnetic maps, model cross-sections, profile plots, inversion diagnostics (observed vs. predicted, residual maps).
- **CLI** — `moho` command for forward modeling, inversion, and data I/O.

---

## Install

```bash
pip install haql-moho
```

For a development install from a clone:

```bash
pip install -e .
```

---

## Quick Start

### Forward Model a Prism (Python)

```python
from moho.core.prism import gravity_prism

gz = gravity_prism(
    x0=-500, y0=-500, z0=100,    # prism top corner (m)
    x1=500,  y1=500,  z1=1000,   # prism bottom corner (m)
    density=500,                  # density contrast (kg/m^3)
    x_obs=0.0, y_obs=0.0, z_obs=0.0,
)
print(f"Gravity anomaly: {gz[0]:.3f} mGal")
```

### Run an Inversion

```python
from moho.inversion.gravity import GravityInversion
import numpy as np

# Define mesh
x_edges = np.linspace(-2000, 2000, 10)
y_edges = np.linspace(-2000, 2000, 10)
z_edges = np.linspace(100, 2000, 6)

# Load survey data
data = np.loadtxt("survey.xyz")
x_obs, y_obs, gz_obs = data[:, 0], data[:, 1], data[:, 2]

# Invert with damping and smoothness
inv = GravityInversion(x_edges, y_edges, z_edges)
model = inv.invert(gz_obs, x_obs, y_obs, alpha=1.0, beta=10.0)
```

### CLI

```bash
# Forward model a prism
moho prism-gravity --x0 -500 --x1 500 --density 300 --output gravity.xyz

# Run demo inversion
moho demo-inversion --nx 8 --ny 8 --nz 5 --alpha 1 --beta 10

# Invert from file
moho invert-grid survey.xyz --alpha 0.5 --beta 5

# Show configuration
moho info
```

---

## Examples

| Example | Description |
|---------|-------------|
| `examples/sedimentary_basin.py` | Gravity over a sedimentary basin, recover density contrast via inversion |
| `examples/salt_dome.py` | Salt dome gravity low with cross-plot validation |

Both examples produce publication-quality figures.

---

## Architecture

```
src/moho/
  core/
    constants.py    Physical constants (G, unit conversions, rock properties)
    prism.py        Gravity and magnetic forward modeling
    grid.py         Regular grid, upward continuation, FFT derivatives
  inversion/
    gravity.py      Gravity inversion (damped LS, Tikhonov, smoothness)
    magnetic.py     Magnetic inversion (placeholder)
  viz/
    plots.py        Maps, cross-sections, profiles, inversion diagnostics
  io/
    data.py         XYZ and Surfer grid I/O
  cli.py            Command-line interface (click)
```

### Forward Model

The gravity anomaly of a rectangular prism with density contrast d_rho is:

```
g_z = G * d_rho * sum((-1)^(i+j+k) * [x*ln(y+r) + y*ln(x+r) - z*arctan(x*y/(z*r))])
```

Summed over the 8 vertices of the prism (Nagy et al., 2000).

### Inversion Objective

```
phi(m) = ||Gm - d||^2 + alpha * ||m - m_ref||^2 + beta * ||Lm||^2
```

Where G is the sensitivity matrix, L is the first-order difference operator (smoothness), alpha controls model norm damping, and beta controls smoothness.

---

## Roadmap

- [x] 3D gravity forward modeling
- [x] Regularized inversion with smoothness constraints
- [x] Grid processing (upward continuation, derivatives)
- [x] Magnetic total-field anomaly
- [ ] Magnetic inversion (joint inversion)
- [ ] Depth weighting (Li & Oldenburg, 1996)
- [ ] Lp-norm inversion (robust / sparse)
- [ ] Structural constraints (cross-gradient)
- [ ] 3D model export (VTK, NetCDF)
- [ ] Jupyter notebook tutorials

---

## Why Moho?

- **Purpose-built** for potential fields — physics, mesh, and constraints tailored to gravity/magnetic inversion
- **Transparent** — readable code, no black-box solvers
- **Lightweight** — pure NumPy/SciPy, no ML frameworks
- **Extensible** — clean OOP design; add new physics or constraints in ~50 lines

---

## License

MIT. See [LICENSE](LICENSE).