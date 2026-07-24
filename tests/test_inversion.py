import numpy as np
from moho.inversion.gravity import GravityInversion
from moho.inversion import GravityInversion

def test_inversion_creation():
    x_edges = np.linspace(-1000, 1000, 5)
    y_edges = np.linspace(-1000, 1000, 5)
    z_edges = np.linspace(100, 1000, 4)
    inv = GravityInversion(x_edges, y_edges, z_edges)
    assert inv.ncells == 4 * 4 * 3


def test_forward_consistency():
    x_edges = np.linspace(-500, 500, 4)
    y_edges = np.linspace(-500, 500, 4)
    z_edges = np.linspace(100, 800, 4)
    inv = GravityInversion(x_edges, y_edges, z_edges)

    model = np.zeros((3, 3, 3))
    model[0, 1, 1] = 500.0
    x_obs = np.array([0.0, 100.0])
    y_obs = np.array([0.0, 0.0])

    gz = inv.forward(model, x_obs, y_obs)
    assert gz.shape == (2,)
    assert gz[0] > gz[1]


def test_jacobian_shape():
    x_edges = np.linspace(-500, 500, 3)
    y_edges = np.linspace(-500, 500, 3)
    z_edges = np.linspace(100, 500, 2)
    inv = GravityInversion(x_edges, y_edges, z_edges)

    x_obs = np.linspace(-400, 400, 10)
    y_obs = np.zeros(10)
    J = inv.build_jacobian(x_obs, y_obs)
    assert J.shape == (10, 4)


def test_inversion_converges_noiseless():
    x_edges = np.linspace(-1000, 1000, 5)
    y_edges = np.linspace(-1000, 1000, 5)
    z_edges = np.linspace(100, 800, 5)
    inv = GravityInversion(x_edges, y_edges, z_edges)

    true_model = np.zeros((4, 4, 4))
    true_model[0, 2, 2] = 400.0

    np.random.seed(42)
    x_obs = np.random.uniform(-800, 800, 100)
    y_obs = np.random.uniform(-800, 800, 100)

    data = inv.forward(true_model, x_obs, y_obs)

    recovered = inv.invert(data, x_obs, y_obs, alpha=1e-6, beta=1e-6, verbose=False)

    residual = data - inv.predicted_
    rms = np.sqrt(np.mean(residual ** 2))
    assert rms < 0.5, f"Noiseless inversion RMS too large: {rms:.4f} mGal"


def test_inversion_with_noise():
    x_edges = np.linspace(-1000, 1000, 5)
    y_edges = np.linspace(-1000, 1000, 5)
    z_edges = np.linspace(100, 800, 5)
    inv = GravityInversion(x_edges, y_edges, z_edges)

    true_model = np.zeros((4, 4, 4))
    true_model[0, 2, 2] = 500.0

    np.random.seed(123)
    x_obs = np.random.uniform(-800, 800, 100)
    y_obs = np.random.uniform(-800, 800, 100)

    data = inv.forward(true_model, x_obs, y_obs)
    data_noisy = data + np.random.normal(0, 0.5, len(data))

    recovered = inv.invert(data_noisy, x_obs, y_obs, alpha=0.5, beta=1.0, verbose=False)

    residual = data_noisy - inv.predicted_
    rms = np.sqrt(np.mean(residual ** 2))
    assert rms < 1.5, f"Noisy inversion RMS too large: {rms:.4f} mGal"


def test_forward_1d_model():
    x_edges = np.linspace(-500, 500, 3)
    y_edges = np.linspace(-500, 500, 3)
    z_edges = np.linspace(100, 500, 2)
    inv = GravityInversion(x_edges, y_edges, z_edges)

    model_1d = np.array([300.0, 0.0, 0.0, 0.0])
    x_obs = np.array([0.0, 200.0])
    y_obs = np.array([0.0, 0.0])

    gz = inv.forward(model_1d, x_obs, y_obs)
    assert gz.shape == (2,)
    assert gz[0] > 0


def test_inversion_with_bounds():
    x_edges = np.linspace(-500, 500, 3)
    y_edges = np.linspace(-500, 500, 3)
    z_edges = np.linspace(100, 500, 2)
    inv = GravityInversion(x_edges, y_edges, z_edges)

    np.random.seed(42)
    x_obs = np.random.uniform(-400, 400, 20)
    y_obs = np.random.uniform(-400, 400, 20)
    data = np.random.normal(0, 0.1, 20)

    recovered = inv.invert(data, x_obs, y_obs, bounds=(-100, 100), alpha=1.0, beta=1.0, verbose=False)
    assert recovered.min() >= -100
    assert recovered.max() <= 100
