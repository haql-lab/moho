import numpy as np
import matplotlib.pyplot as plt
from moho.core.prism import gravity_prism_3d
from moho.core.grid import regular_grid
from moho.inversion import GravityInversion
from moho.viz import plot_gravity_map, plot_inversion_results


np.random.seed(42)

print("=" * 60)
print("  Moho Geophysics — Sedimentary Basin Model")
print("=" * 60)

nx, ny = 6, 6
x_edges = np.linspace(-3000, 3000, nx + 1)
y_edges = np.linspace(-3000, 3000, ny + 1)
z_edges = np.linspace(100, 1000, 5)

nz = len(z_edges) - 1
print(f"\nModel: {nx}x{ny}x{nz} cells ({nx*ny*nz} total)")
print(f"  X range: {x_edges[0]:.0f} to {x_edges[-1]:.0f} m")
print(f"  Y range: {y_edges[0]:.0f} to {y_edges[-1]:.0f} m")
print(f"  Z range: {z_edges[0]:.0f} to {z_edges[-1]:.0f} m")

true_model = np.zeros((nz, ny, nx))
cx, cy = nx // 2, ny // 2
for k in range(nz):
    depth = (z_edges[k] + z_edges[k + 1]) / 2
    r = int(2 * (1 - depth / 1000)) + 1
    for j in range(max(0, cy - r), min(ny, cy + r + 1)):
        for i in range(max(0, cx - r), min(nx, cx + r + 1)):
            dist = np.sqrt((i - cx) ** 2 + (j - cy) ** 2)
            if dist <= r:
                true_model[k, j, i] = -350 * (1 - depth / 1000)

print(f"  True model: basin with density contrast -350 to 0 kg/m³")
print(f"  Max depth: ~1000 m at center")

xg, yg = regular_grid(-2500, 2500, 50, -2500, 2500, 50)
x_obs = xg.ravel()
y_obs = yg.ravel()
z_obs = np.zeros_like(x_obs)

data_true = gravity_prism_3d(x_edges, y_edges, z_edges, true_model, x_obs, y_obs, z_obs)
data_obs = data_true + np.random.normal(0, 0.02, len(x_obs))

print(f"\nGravity data:")
print(f"  Range: {data_obs.min():.3f} to {data_obs.max():.3f} mGal")
print(f"  Noise: 0.02 mGal added")

fig1, ax1 = plot_gravity_map(x_obs, y_obs, data_obs,
                               title='Observed Gravity — Sedimentary Basin')
fig1.savefig('basin_gravity.png', dpi=150)
print("\n  -> Saved basin_gravity.png")

inv = GravityInversion(x_edges, y_edges, z_edges, z_obs=0.0)

print(f"\nInverting {len(x_obs)} observations over {inv.ncells} cells...")
recovered = inv.invert(
    data_obs, x_obs, y_obs,
    alpha=1e-4, beta=1e-3,
    reference_model=np.zeros(inv.ncells),
    max_iter=50,
    verbose=True,
)

model_3d = recovered.reshape(inv.nz, inv.ny, inv.nx)

residual = data_obs - inv.predicted_
rms = np.sqrt(np.mean(residual ** 2))
print(f"\nResults:")
print(f"  RMS misfit: {rms:.4f} mGal")
print(f"  Recovered density range: [{model_3d.min():.1f}, {model_3d.max():.1f}] kg/m³")

fig2, axes = plot_inversion_results(
    x_obs, y_obs, data_obs, inv.predicted_,
    x_edges, z_edges, model_3d[:, ny // 2, :],
    title=f'Basin Inversion — RMS={rms:.3f} mGal',
)
fig2.savefig('basin_inversion.png', dpi=150)
print("  -> Saved basin_inversion.png")

fig3, ax3 = plt.subplots(figsize=(8, 4))
x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
ax3.plot(x_centers, true_model[:, ny // 2, :].sum(axis=0), 'b-o', label='True', markersize=6)
ax3.plot(x_centers, model_3d[:, ny // 2, :].sum(axis=0), 'r-s', label='Recovered', markersize=6)
ax3.set_xlabel('Distance (m)')
ax3.set_ylabel('Depth-integrated density contrast (kg/m³)')
ax3.set_title('Profile Comparison (y=0)')
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.tight_layout()
fig3.savefig('basin_profile.png', dpi=150)
print("  -> Saved basin_profile.png")

print("\nDone! Run: python sedimentary_basin.py")
