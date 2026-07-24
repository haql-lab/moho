# Moho — Gravity & Magnetic Inversion Toolkit

**Moho** is a Python framework for potential-fields geophysics: forward modeling, regularized inversion, grid processing, and visualization of gravity and magnetic data. Named after the Mohorovičić discontinuity — the boundary between Earth's crust and mantle.

Built by **Moho Geophysics** for exploration geophysics, mineral targeting, and subsurface imaging.

---

## Features

- **3D Gravity Forward Modeling** — Rectangular prism formulation (Plouff, 1976; Nagy, 2000). Compute the vertical gravity anomaly of arbitrary 3D density distributions.
- **Magnetic Forward Modeling** — Total-field magnetic anomaly from magnetized prisms.
- **Regularized Inversion** — Damped least-squares with Tikhonov regularization and first-order smoothness. Handles noisy data, bounds constraints, and reference models.
- **Grid Processing** — Upward continuation and vertical derivatives via FFT.
- **Visualization** — Gravity/magnetic maps, model cross-sections, profile plots, inversion diagnostics (observed vs. predicted, residual maps).
- **CLI** — `moho` command with forward modeling, inversion, and data I/O.

---

## Quick Start

### Install

```bash
pip install moho
```

Or from source:

```bash
git clone https://github.com/moho-geophysics/moho.git
cd moho
pip install -e .
```

### Forward Model a Prism

```python
from moho.core.prism import gravity_prism

gz = gravity_prism(
    x0=-500, y0=-500, z0=100,   # prism top corner (m)
    x1=500,  y1=500,  z1=1000,  # prism bottom corner (m)
    density=500,                 # density contrast (kg/m³)
    x_obs=0.0, y_obs=0.0,       # observation point
    z_obs=0.0,
)
print(f"Gravity anomaly at center: {gz[0]:.3f} mGal")
```

### Run an Inversion

```python
from moho.inversion import GravityInversion
import numpy as np

# Define mesh
x_edges = np.linspace(-2000, 2000, 10)
y_edges = np.linspace(-2000, 2000, 10)
z_edges = np.linspace(100, 2000, 6)

# Create observations
x_obs = np.random.uniform(-1800, 1800, 200)
y_obs = np.random.uniform(-1800, 1800, 200)

# Load data (mGal)
data = np.loadtxt('survey.xyz')[:, 2]

# Invert
inv = GravityInversion(x_edges, y_edges, z_edges)
model = inv.invert(data, x_obs, y_obs, alpha=1.0, beta=10.0)
```

### CLI

```bash
# Forward model a prism
moho prism-gravity --x0 -500 --x1 500 --density 300 --output gravity.xyz

# Run demo inversion
moho demo-inversion --nx 8 --ny 8 --nz 5 --alpha 1 --beta 10

# Invert from file
moho invert-grid survey.xyz --alpha 0.5 --beta 5

# Show info
moho info
```

---

## Examples

| Example | Description | Run |
|---------|-------------|-----|
| `examples/sedimentary_basin.py` | Gravity over a sedimentary basin, inversion to recover density contrast | `python examples/sedimentary_basin.py` |
| `examples/salt_dome.py` | Salt dome gravity low, inversion with cross-plot validation | `python examples/salt_dome.py` |

Both examples produce publication-quality figures in the current directory.

---

## Architecture

```
moho/
├── core/
│   ├── constants.py    # Physical constants (G, unit conversions, rock properties)
│   ├── prism.py        # Gravity & magnetic forward modeling
│   └── grid.py         # Regular grid, upward continuation, derivatives
├── inversion/
│   ├── gravity.py      # Gravity inversion (damped LS, Tikhonov, smoothness)
│   └── magnetic.py     # Magnetic inversion (placeholder for future)
├── viz/
│   └── plots.py        # Map, profile, section, and inversion result plots
├── io/
│   └── data.py         # XYZ and Surfer grid I/O
└── cli.py              # Command-line interface
```

### Forward Model

The gravity anomaly of a rectangular prism with density contrast Δρ is:

```
g_z = G·Δρ · Σ(-1)^{i+j+k} [ x·ln(y+r) + y·ln(x+r) - z·arctan(x·y/(z·r)) ]
```

Summed over the 8 vertices of the prism (Nagy et al., 2000).

### Inversion

Minimizes the objective:

```
φ(m) = ||Gm - d||² + α·||m - m_ref||² + β·||Lm||²
```

where G is the sensitivity matrix, L is the first-order difference operator (smoothness), α controls model norm damping, and β controls smoothness.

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
- [ ] API for 3D model export (VTK, NetCDF)
- [ ] Jupyter notebook tutorials

---

## Why Moho?

Unlike general-purpose inversion libraries, **Moho** is:

- **Purpose-built** for potential fields — the physics, mesh, and constraints are tailored to gravity/magnetic inversion.
- **Transparent** — readable code, no black-box solvers. Every term in the objective is explicit.
- **Lightweight** — pure NumPy/SciPy, no heavy ML frameworks or proprietary dependencies.
- **Extensible** — clean OOP design. Add new physics, regularizers, or constraints in ~50 lines.

---

## License

MIT License. See `LICENSE`.

---

*Moho Geophysics — From potential fields to subsurface understanding.*
