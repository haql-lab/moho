import numpy as np
import matplotlib.pyplot as plt
from moho.core.prism import gravity_prism_3d
from moho.core.grid import regular_grid
from moho.inversion import GravityInversion
from moho.viz import plot_gravity_map, plot_model_section, plot_inversion_results


np.random.seed(7)

print("=" * 60)
print("  Moho Geophysics — Salt Dome Model")
print("=" * 60)

nx, ny = 10, 10
x_edges = np.linspace(-2000, 2000, nx + 1)
y_edges = np.linspace(-2000, 2000, ny + 1)
z_edges = np.linspace(200, 1500, 6)

print(f"\nModel: {nx}x{ny}x{len(z_edges)-1} cells")
print(f"  X range: {x_edges[0]:.0f} to {x_edges[-1]:.0f} m")
print(f"  Y range: {y_edges[0]:.0f} to {y_edges[-1]:.0f} m")
print(f"  Z range: {z_edges[0]:.0f} to {z_edges[-1]:.0f} m")

true_model = np.zeros((len(z_edges) - 1, ny, nx))
cx, cy = nx // 2, ny // 2

for k in range(len(z_edges) - 1):
    z_center = (z_edges[k] + z_edges[k + 1]) / 2
    if z_center < 800:
        for j in range(ny):
            for i in range(nx):
                dist = np.sqrt((i - cx) ** 2 + (j - cy) ** 2)
                if dist <= 2:
                    true_model[k, j, i] = -400.0

print(f"  Salt dome: density contrast -400 kg/m³ (ρ_salt ≈ 2200 vs ρ_sediment ≈ 2600)")
print(f"  Dimensions: ~800 m wide, ~800 m tall")

xg, yg = regular_grid(-1800, 1800, 50, -1800, 1800, 50)
x_obs = xg.ravel()
y_obs = yg.ravel()
z_obs = np.zeros_like(x_obs)

data_true = gravity_prism_3d(x_edges, y_edges, z_edges, true_model, x_obs, y_obs, z_obs)
data_obs = data_true + np.random.normal(0, 0.01, len(x_obs))

print(f"\nGravity data:")
print(f"  Range: {data_obs.min():.3f} to {data_obs.max():.3f} mGal")

fig1, ax1 = plot_gravity_map(x_obs, y_obs, data_obs,
                               title='Gravity Anomaly — Salt Dome')
fig1.savefig('salt_dome_gravity.png', dpi=150)
print("  -> Saved salt_dome_gravity.png")

fig_section, _ = plot_model_section(
    x_edges, z_edges, true_model[:, ny // 2, :],
    title='True Salt Dome Model (y=0 section)',
)
fig_section.savefig('salt_dome_true_section.png', dpi=150)
print("  -> Saved salt_dome_true_section.png")

inv = GravityInversion(x_edges, y_edges, z_edges, z_obs=0.0)

print(f"\nInverting {len(x_obs)} observations over {inv.ncells} cells...")
recovered = inv.invert(
    data_obs, x_obs, y_obs,
    alpha=1e-4, beta=1e-3,
    verbose=True,
)

model_3d = recovered.reshape(inv.nz, inv.ny, inv.nx)

residual = data_obs - inv.predicted_
rms = np.sqrt(np.mean(residual ** 2))
print(f"\nResults:")
print(f"  RMS misfit: {rms:.4f} mGal")
print(f"  Max recovered contrast: {abs(model_3d).max():.1f} kg/m³")

fig2, axes = plot_inversion_results(
    x_obs, y_obs, data_obs, inv.predicted_,
    x_edges, z_edges, model_3d[:, ny // 2, :],
    title=f'Salt Dome Inversion — RMS={rms:.3f} mGal',
)
fig2.savefig('salt_dome_inversion.png', dpi=150)
print("  -> Saved salt_dome_inversion.png")

fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
x_c = 0.5 * (x_edges[:-1] + x_edges[1:])
z_c = 0.5 * (z_edges[:-1] + z_edges[1:])

true_profile = np.array([true_model[:, ny // 2, i].sum() for i in range(nx)])
rec_profile = np.array([model_3d[:, ny // 2, i].sum() for i in range(nx)])

ax1.plot(x_c, true_profile, 'b-o', label='True', markersize=4)
ax1.plot(x_c, rec_profile, 'r-s', label='Recovered', markersize=4)
ax1.set_xlabel('Distance (m)')
ax1.set_ylabel('Depth-integrated contrast (kg/m³)')
ax1.set_title('Profile at y=0')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(true_profile, rec_profile, 'ko', markersize=4)
coeffs = np.polyfit(true_profile, rec_profile, 1)
p = np.poly1d(coeffs)
r2 = np.corrcoef(true_profile, rec_profile)[0, 1] ** 2
ax2.plot(true_profile, p(true_profile), 'r-', label=f'R²={r2:.3f}')
ax2.set_xlabel('True (kg/m³)')
ax2.set_ylabel('Recovered (kg/m³)')
ax2.set_title('Cross-plot')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_aspect('equal')

plt.tight_layout()
fig3.savefig('salt_dome_profile.png', dpi=150)
print("  -> Saved salt_dome_profile.png")

print("\nDone!")
