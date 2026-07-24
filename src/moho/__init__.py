from moho.core import constants
from moho.core.prism import gravity_prism, gravity_prism_3d, magnetic_prism
from moho.core.grid import compute_grid, regular_grid
from moho.inversion import GravityInversion, MagneticInversion
from moho.viz import plot_gravity_map, plot_profile, plot_model_section, plot_inversion_results
from moho.io import load_surfer_grid, load_xyz, save_xyz

__version__ = "0.1.0"
__author__ = "Moho Geophysics"
