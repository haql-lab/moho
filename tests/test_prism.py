import numpy as np
from moho.core.prism import gravity_prism, gravity_prism_3d


def test_gravity_prism_single_point():
    gz = gravity_prism(0, 0, 100, 100, 100, 500, 300.0, 0.0, 0.0, 0.0)
    assert gz.shape == (1,)
    assert gz[0] > 0, "Gravity should be positive above a positive density prism"


def test_gravity_prism_symmetry():
    gz1 = gravity_prism(-50, -50, 100, 50, 50, 500, 300.0, 100.0, 0.0, 0.0)
    gz2 = gravity_prism(-50, -50, 100, 50, 50, 500, 300.0, -100.0, 0.0, 0.0)
    assert abs(gz1[0] - gz2[0]) < 1e-10


def test_gravity_prism_zero_density():
    gz = gravity_prism(0, 0, 100, 100, 100, 500, 0.0, 0.0, 0.0, 0.0)
    assert abs(gz[0]) < 1e-15


def test_gravity_prism_deeper_weaker():
    shallow = gravity_prism(0, 0, 50, 100, 100, 200, 300.0, 50.0, 50.0, 0.0)
    deep = gravity_prism(0, 0, 500, 100, 100, 800, 300.0, 50.0, 50.0, 0.0)
    assert shallow[0] > deep[0], "Deeper prism should produce weaker anomaly"


def test_gravity_prism_multiple_points():
    x = np.array([-100, 0, 100])
    y = np.array([0, 0, 0])
    z = np.array([0, 0, 0])
    gz = gravity_prism(-50, -50, 100, 50, 50, 500, 300.0, x, y, z)
    assert gz.shape == (3,)
    assert gz[1] > gz[0], "Central point should have larger anomaly"


def test_gravity_prism_5x5_grid():
    x_obs = np.linspace(-500, 500, 5)
    y_obs = np.linspace(-500, 500, 5)
    xg, yg = np.meshgrid(x_obs, y_obs)
    gz = gravity_prism(-200, -200, 100, 200, 200, 800, 500.0, xg.ravel(), yg.ravel(), np.zeros(25))
    assert gz.shape == (25,)
    assert gz.max() > 0


def test_gravity_prism_negative_density():
    gz = gravity_prism(0, 0, 100, 100, 100, 500, -300.0, 0.0, 0.0, 0.0)
    assert gz[0] < 0, "Negative density should produce negative gravity anomaly"


def test_gravity_prism_3d_single():
    x_edges = np.array([-100, 100])
    y_edges = np.array([-100, 100])
    z_edges = np.array([100, 500])
    densities = np.ones((1, 1, 1)) * 500.0
    gz = gravity_prism_3d(x_edges, y_edges, z_edges, densities, [0.0], [0.0], [0.0])
    assert gz[0] > 0


def test_gravity_prism_3d_multiple_cells():
    x_edges = np.array([-200, 0, 200])
    y_edges = np.array([-200, 0, 200])
    z_edges = np.array([100, 300, 500])
    densities = np.zeros((2, 2, 2))
    densities[0, 0, 0] = 300.0
    gz = gravity_prism_3d(
        x_edges, y_edges, z_edges, densities,
        np.array([0.0]), np.array([0.0]), np.array([0.0])
    )
    assert gz[0] > 0


def test_gravity_prism_3d_no_density():
    x_edges = np.array([-100, 100])
    y_edges = np.array([-100, 100])
    z_edges = np.array([100, 500])
    densities = np.zeros((1, 1, 1))
    gz = gravity_prism_3d(x_edges, y_edges, z_edges, densities, [0.0], [0.0], [0.0])
    assert abs(gz[0]) < 1e-15


def test_negative_density_3d():
    x_edges = np.array([-100, 100])
    y_edges = np.array([-100, 100])
    z_edges = np.array([100, 500])
    densities = np.ones((1, 1, 1)) * -500.0
    gz = gravity_prism_3d(x_edges, y_edges, z_edges, densities, [0.0], [0.0], [0.0])
    assert gz[0] < 0
