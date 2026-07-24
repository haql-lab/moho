import numpy as np
from moho.core.constants import GRAVITATIONAL_CONSTANT, SI2MGal, G_MAGNETIC


def gravity_prism(
    x0, y0, z0,
    x1, y1, z1,
    density,
    x_obs, y_obs, z_obs,
):
    xo = np.atleast_1d(np.asarray(x_obs, dtype=np.float64))
    yo = np.atleast_1d(np.asarray(y_obs, dtype=np.float64))
    zo = np.atleast_1d(np.asarray(z_obs, dtype=np.float64))

    result = np.zeros_like(xo)
    for k in (0, 1):
        zk = zo - (z0 if k == 0 else z1)
        for j in (0, 1):
            yj = yo - (y0 if j == 0 else y1)
            for i in (0, 1):
                xi = xo - (x0 if i == 0 else x1)
                r = np.sqrt(xi * xi + yj * yj + zk * zk)
                term = (
                    xi * np.log(yj + r)
                    + yj * np.log(xi + r)
                    - zk * np.arctan(xi * yj / (zk * r + 1e-30))
                )
                sign = 1 if (i + j + k) % 2 == 0 else -1
                result += sign * term

    result *= GRAVITATIONAL_CONSTANT * density
    result *= SI2MGal
    return result


def gravity_prism_3d(
    x_edges, y_edges, z_edges,
    densities,
    x_obs, y_obs, z_obs,
):
    nz = len(z_edges) - 1
    ny = len(y_edges) - 1
    nx = len(x_edges) - 1

    xo = np.asarray(x_obs, dtype=np.float64)
    yo = np.asarray(y_obs, dtype=np.float64)
    zo = np.asarray(z_obs, dtype=np.float64)

    total = np.zeros_like(xo)
    for k in range(nz):
        z0 = z_edges[k]
        z1 = z_edges[k + 1]
        for j in range(ny):
            y0 = y_edges[j]
            y1 = y_edges[j + 1]
            for i in range(nx):
                d = densities[k, j, i]
                if abs(d) < 1e-15:
                    continue
                x0 = x_edges[i]
                x1_ = x_edges[i + 1]
                total += gravity_prism(x0, y0, z0, x1_, y1, z1, d, xo, yo, zo)

    return total


def magnetic_prism(
    x0, y0, z0,
    x1, y1, z1,
    magnetization_x, magnetization_y, magnetization_z,
    x_obs, y_obs, z_obs,
    inclination, declination, field_strength,
):
    xo = np.asarray(x_obs, dtype=np.float64)
    yo = np.asarray(y_obs, dtype=np.float64)
    zo = np.asarray(z_obs, dtype=np.float64)

    i_rad = np.radians(inclination)
    d_rad = np.radians(declination)
    fx = np.cos(i_rad) * np.cos(d_rad)
    fy = np.cos(i_rad) * np.sin(d_rad)
    fz = np.sin(i_rad)

    mx = magnetization_x
    my = magnetization_y
    mz = magnetization_z

    result = np.zeros_like(xo)
    for k in (0, 1):
        zk = zo - (z0 if k == 0 else z1)
        for j in (0, 1):
            yj = yo - (y0 if j == 0 else y1)
            for i_ in (0, 1):
                xi = xo - (x0 if i_ == 0 else x1)
                r = np.sqrt(xi * xi + yj * yj + zk * zk)

                log_r_plus_y = np.log(r + yj + 1e-30)
                log_r_plus_x = np.log(r + xi + 1e-30)
                atan_term = np.arctan2(xi * yj, zk * r + 1e-30)

                potential = (
                    mx * (yj * log_r_plus_y + zk * log_r_plus_x - xi * atan_term)
                    + my * (xi * log_r_plus_x + zk * log_r_plus_y - yj * atan_term)
                    + mz * (xi * log_r_plus_y + yj * log_r_plus_x + zk * atan_term)
                )

                sign = 1 if (i_ + j + k) % 2 == 0 else -1
                result += sign * potential

    result *= G_MAGNETIC
    result *= fx + fy + fz
    return result
