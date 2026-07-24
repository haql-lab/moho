import sys
import numpy as np
import click
from moho.core.prism import gravity_prism, gravity_prism_3d
from moho.core.grid import regular_grid
from moho.inversion import GravityInversion


@click.group()
def cli():
    pass


@cli.command()
@click.option('--x0', type=float, required=True)
@click.option('--x1', type=float, required=True)
@click.option('--y0', type=float, default=-500)
@click.option('--y1', type=float, default=500)
@click.option('--z0', type=float, default=100)
@click.option('--z1', type=float, default=1000)
@click.option('--density', type=float, default=300)
@click.option('--nx', type=int, default=50)
@click.option('--ny', type=int, default=50)
@click.option('--output', type=str, default=None)
def prism_gravity(x0, x1, y0, y1, z0, z1, density, nx, ny, output):
    xg, yg = regular_grid(x0 - 2000, x1 + 2000, nx, y0 - 2000, y1 + 2000, ny)
    x_obs = xg.ravel()
    y_obs = yg.ravel()
    z_obs = np.zeros_like(x_obs)

    gz = gravity_prism(x0, y0, z0, x1, y1, z1, density, x_obs, y_obs, z_obs)

    click.echo(f"Gravity forward model: {nx}x{ny} = {len(x_obs)} points")
    click.echo(f"  Min: {gz.min():.3f} mGal")
    click.echo(f"  Max: {gz.max():.3f} mGal")

    if output:
        data = np.column_stack([x_obs, y_obs, gz])
        np.savetxt(output, data, fmt='%.4f', header='x y gravity_mgal')
        click.echo(f"  Saved to {output}")


@cli.command()
@click.option('--nx', type=int, default=8)
@click.option('--ny', type=int, default=8)
@click.option('--nz', type=int, default=5)
@click.option('--alpha', type=float, default=1e-4)
@click.option('--beta', type=float, default=1e-3)
@click.option('--noise', type=float, default=0.1)
@click.option('--output', type=str, default=None)
def demo_inversion(nx, ny, nz, alpha, beta, noise, output):
    np.random.seed(42)

    x_edges = np.linspace(-2000, 2000, nx + 1)
    y_edges = np.linspace(-2000, 2000, ny + 1)
    z_edges = np.linspace(100, 2000, nz + 1)

    true_model = np.zeros((nz, ny, nx))
    true_model[0, ny // 2 - 1:ny // 2 + 1, nx // 2 - 1:nx // 2 + 1] = 300.0

    x_obs = np.random.uniform(-1800, 1800, 200)
    y_obs = np.random.uniform(-1800, 1800, 200)

    inv = GravityInversion(x_edges, y_edges, z_edges)
    data_true = inv.forward(true_model, x_obs, y_obs)
    data_obs = data_true + np.random.normal(0, noise, len(x_obs))

    click.echo(f"Inversion: {nx}x{ny}x{nz} cells, {len(x_obs)} observations")
    click.echo(f"  True model: density anomaly in center cell = 300 kg/m³")
    click.echo(f"  Data range: {data_obs.min():.2f} to {data_obs.max():.2f} mGal")
    click.echo(f"  Noise std: {noise} mGal")

    recovered = inv.invert(data_obs, x_obs, y_obs, alpha=alpha, beta=beta)

    model_3d = recovered.reshape(nz, ny, nx)
    click.echo(f"\nRecovered max density: {model_3d.max():.1f} kg/m³")
    click.echo(f"Recovered min density: {model_3d.min():.1f} kg/m³")

    if output:
        np.savetxt(output, np.column_stack([x_obs, y_obs, data_obs, inv.predicted_]),
                   fmt='%.4f', header='x y observed predicted')


@cli.command()
@click.argument('input_file', type=str)
@click.option('--output', type=str, default=None)
@click.option('--alpha', type=float, default=1e-4)
@click.option('--beta', type=float, default=1e-3)
@click.option('--nx', type=int, default=10)
@click.option('--ny', type=int, default=10)
@click.option('--nz', type=int, default=5)
def invert_grid(input_file, output, alpha, beta, nx, ny, nz):
    data = np.loadtxt(input_file)
    x_obs = data[:, 0]
    y_obs = data[:, 1]
    values = data[:, 2]

    x_edges = np.linspace(x_obs.min(), x_obs.max(), nx + 1)
    y_edges = np.linspace(y_obs.min(), y_obs.max(), ny + 1)
    z_edges = np.linspace(100, 2000, nz + 1)

    inv = GravityInversion(x_edges, y_edges, z_edges)
    click.echo(f"Inverting {len(x_obs)} points over {nx}x{ny}x{nz} cells...")

    model = inv.invert(values, x_obs, y_obs, alpha=alpha, beta=beta)
    model_3d = model.reshape(nz, ny, nx)

    click.echo(f"  RMS misfit: {np.sqrt(np.mean((values - inv.predicted_) ** 2)):.4f} mGal")
    click.echo(f"  Model range: [{model.min():.1f}, {model.max():.1f}] kg/m³")

    if output:
        np.save(output, model_3d)
        click.echo(f"  Model saved to {output}.npy")


@cli.command()
def info():
    click.echo("Moho Geophysics — Gravity & Magnetics Inversion Toolkit")
    click.echo("Version 0.1.0")
    click.echo("")
    click.echo("Capabilities:")
    click.echo("  - 3D gravity forward modeling (rectangular prisms)")
    click.echo("  - Magnetic forward modeling")
    click.echo("  - Regularized least-squares inversion")
    click.echo("  - Grid processing (upward continuation, derivatives)")
    click.echo("  - Visualization and data I/O")


if __name__ == '__main__':
    cli()
