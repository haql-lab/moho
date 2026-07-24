import numpy as np


def regular_grid(x_min, x_max, nx, y_min, y_max, ny):
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    x_grid, y_grid = np.meshgrid(x, y)
    return x_grid, y_grid


def compute_grid(x_obs, y_obs, values):
    x = np.asarray(x_obs, dtype=np.float64)
    y = np.asarray(y_obs, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)

    xi = np.linspace(x.min(), x.max(), 64)
    yi = np.linspace(y.min(), y.max(), 64)
    xi, yi = np.meshgrid(xi, yi)

    from scipy.interpolate import griddata
    zi = griddata(np.column_stack([x, y]), v, (xi, yi), method='cubic')
    return xi, yi, zi


def upward_continue(grid, dz, dx, dy):
    from numpy.fft import fft2, ifft2, fftfreq
    ny, nx = grid.shape
    kx = 2 * np.pi * fftfreq(nx, dx)
    ky = 2 * np.pi * fftfreq(ny, dy)
    kx, ky = np.meshgrid(kx, ky)
    k = np.sqrt(kx ** 2 + ky ** 2)

    f = fft2(grid)
    f_up = f * np.exp(-k * dz)
    return np.real(ifft2(f_up))


def vertical_derivative(grid, dx, dy, order=1):
    from numpy.fft import fft2, ifft2, fftfreq
    ny, nx = grid.shape
    kx = 2 * np.pi * fftfreq(nx, dx)
    ky = 2 * np.pi * fftfreq(ny, dy)
    kx, ky = np.meshgrid(kx, ky)
    k = np.sqrt(kx ** 2 + ky ** 2)

    f = fft2(grid)
    f_deriv = f * (k ** order)
    return np.real(ifft2(f_deriv))
