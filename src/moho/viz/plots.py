import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from moho.core.grid import compute_grid


def plot_gravity_map(x, y, gravity_data, title=None, cmap='RdBu_r', figsize=(10, 8)):
    fig, ax = plt.subplots(figsize=figsize)
    xi, yi, zi = compute_grid(x, y, gravity_data)
    im = ax.pcolormesh(xi, yi, zi, cmap=cmap, shading='auto')
    cb = fig.colorbar(im, ax=ax, label='Gravity Anomaly (mGal)')
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_aspect('equal')
    if title:
        ax.set_title(title)
    plt.tight_layout()
    return fig, ax


def plot_magnetic_map(x, y, magnetic_data, title=None, cmap='RdBu_r', figsize=(10, 8)):
    return plot_gravity_map(x, y, magnetic_data, title or 'Magnetic Anomaly (nT)', cmap, figsize)


def plot_profile(x, y, data, title='Profile', figsize=(10, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, data, 'k-', linewidth=1.5)
    ax.fill_between(x, data, alpha=0.3)
    ax.set_xlabel('Distance (m)')
    ax.set_ylabel('Anomaly (mGal)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig, ax


def plot_model_section(
    x_edges, z_edges, densities,
    title='Density Model Section',
    cmap='viridis',
    figsize=(10, 5),
):
    nx = len(x_edges) - 1
    nz = len(z_edges) - 1
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.pcolormesh(x_edges, z_edges, densities, cmap=cmap, shading='flat')
    cb = fig.colorbar(im, ax=ax, label='Density Contrast (kg/m³)')
    ax.set_xlabel('Distance (m)')
    ax.set_ylabel('Depth (m)')
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_aspect('auto')
    plt.tight_layout()
    return fig, ax


def plot_inversion_results(
    x_obs, y_obs, data_obs, data_pred,
    x_edges, z_edges, model_section,
    title='Inversion Results',
    figsize=(14, 10),
):
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    xi, yi, zi = compute_grid(x_obs, y_obs, data_obs)
    im0 = axes[0, 0].pcolormesh(xi, yi, zi, cmap='RdBu_r', shading='auto')
    fig.colorbar(im0, ax=axes[0, 0], label='mGal')
    axes[0, 0].set_title('Observed Gravity')
    axes[0, 0].set_aspect('equal')

    xi, yi, zp = compute_grid(x_obs, y_obs, data_pred)
    im1 = axes[0, 1].pcolormesh(xi, yi, zp, cmap='RdBu_r', shading='auto')
    fig.colorbar(im1, ax=axes[0, 1], label='mGal')
    axes[0, 1].set_title('Predicted Gravity')
    axes[0, 1].set_aspect('equal')

    residual = data_obs - data_pred
    rms = np.sqrt(np.mean(residual ** 2))
    xi, yi, zr = compute_grid(x_obs, y_obs, residual)
    im2 = axes[1, 0].pcolormesh(xi, yi, zr, cmap='RdBu_r', shading='auto')
    fig.colorbar(im2, ax=axes[1, 0], label='mGal')
    axes[1, 0].set_title(f'Residual (RMS={rms:.3f} mGal)')
    axes[1, 0].set_aspect('equal')

    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    im3 = axes[1, 1].pcolormesh(
        x_edges, z_edges, model_section, cmap='viridis', shading='flat'
    )
    fig.colorbar(im3, ax=axes[1, 1], label='Density Contrast (kg/m³)')
    axes[1, 1].set_title('Recovered Model (y-slice)')
    axes[1, 1].set_xlabel('Distance (m)')
    axes[1, 1].set_ylabel('Depth (m)')
    axes[1, 1].invert_yaxis()

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    return fig, axes
