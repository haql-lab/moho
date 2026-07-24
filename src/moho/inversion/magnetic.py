import numpy as np
from moho.inversion.gravity import GravityInversion


class MagneticInversion(GravityInversion):
    def __init__(self, x_edges, y_edges, z_edges, z_obs=0.0):
        super().__init__(x_edges, y_edges, z_edges, z_obs)
