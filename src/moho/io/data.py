import numpy as np


def load_xyz(filename):
    data = np.loadtxt(filename)
    if data.shape[1] < 3:
        raise ValueError("XYZ file must have at least 3 columns: x, y, value")
    return data[:, 0], data[:, 1], data[:, 2]


def save_xyz(filename, x, y, values, fmt='%.6f'):
    data = np.column_stack([x, y, values])
    header = 'x y value'
    np.savetxt(filename, data, fmt=fmt, header=header)


def load_surfer_grid(filename):
    with open(filename, 'r') as f:
        nx = int(f.readline().strip())
        ny = int(f.readline().strip())
        x_min = float(f.readline().strip())
        x_max = float(f.readline().strip())
        y_min = float(f.readline().strip())
        y_max = float(f.readline().strip())
        z_min = float(f.readline().strip())
        z_max = float(f.readline().strip())

    data = np.loadtxt(filename, skiprows=8)
    z = data.reshape(ny, nx)
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    return x, y, z
