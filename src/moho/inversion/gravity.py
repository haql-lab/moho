import numpy as np
from moho.core.prism import gravity_prism_3d


class GravityInversion:
    def __init__(self, x_edges, y_edges, z_edges, z_obs=0.0):
        self.x_edges = np.asarray(x_edges, dtype=np.float64)
        self.y_edges = np.asarray(y_edges, dtype=np.float64)
        self.z_edges = np.asarray(z_edges, dtype=np.float64)
        self.z_obs = z_obs
        self._build_indices()

    def _build_indices(self):
        nx = len(self.x_edges) - 1
        ny = len(self.y_edges) - 1
        nz = len(self.z_edges) - 1
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.ncells = nx * ny * nz

    def forward(self, densities, x_obs, y_obs):
        densities = np.asarray(densities, dtype=np.float64)
        if densities.ndim == 1:
            densities = densities.reshape(self.nz, self.ny, self.nx)
        return gravity_prism_3d(
            self.x_edges, self.y_edges, self.z_edges,
            densities,
            x_obs, y_obs,
            np.full_like(x_obs, self.z_obs),
        )

    def build_jacobian(self, x_obs, y_obs):
        n_obs = len(x_obs)
        nc = self.ncells
        J = np.zeros((n_obs, nc), dtype=np.float64)

        zo = np.full(n_obs, self.z_obs)
        xo = np.asarray(x_obs, dtype=np.float64)
        yo = np.asarray(y_obs, dtype=np.float64)

        cell_idx = 0
        for k in range(self.nz):
            z0 = self.z_edges[k]
            z1 = self.z_edges[k + 1]
            for j in range(self.ny):
                y0 = self.y_edges[j]
                y1 = self.y_edges[j + 1]
                for i in range(self.nx):
                    x0 = self.x_edges[i]
                    x1 = self.x_edges[i + 1]
                    J[:, cell_idx] = gravity_prism_3d(
                        self.x_edges[i:i+2],
                        self.y_edges[j:j+2],
                        self.z_edges[k:k+2],
                        np.ones((1, 1, 1)),
                        xo, yo, zo,
                    )
                    cell_idx += 1

        return J

    def invert(
        self,
        data,
        x_obs, y_obs,
        alpha=1.0,
        beta=1.0,
        reference_model=None,
        bounds=None,
        max_iter=50,
        tol=1e-6,
        verbose=True,
    ):
        data = np.asarray(data, dtype=np.float64)
        n_obs = len(data)

        if reference_model is None:
            reference_model = np.zeros(self.ncells)
        ref = np.asarray(reference_model, dtype=np.float64)

        J = self.build_jacobian(x_obs, y_obs)

        L = np.zeros((self.ncells - 1, self.ncells), dtype=np.float64)
        for i in range(self.ncells - 1):
            L[i, i] = -1
            L[i, i + 1] = 1

        m = ref.copy()
        lm_damping = 1.0

        for iteration in range(max_iter):
            pred = J @ m
            residual = data - pred
            Lm = L @ m

            cost_data = 0.5 * np.dot(residual, residual)
            cost_model = 0.5 * alpha * np.sum((m - ref) ** 2)
            cost_smooth = 0.5 * beta * np.dot(Lm, Lm)
            cost = cost_data + cost_model + cost_smooth

            if verbose:
                rms = np.sqrt(np.mean(residual ** 2))
                print(f"  Iter {iteration:3d}: RMS={rms:.4f} mGal  Cost={cost:.4e}  LM={lm_damping:.2e}")

            if iteration > 0 and abs(cost - prev_cost) / (abs(cost) + 1e-10) < tol:
                if verbose:
                    print("  Converged.")
                break
            prev_cost = cost

            grad = -J.T @ residual + alpha * (m - ref) + beta * (L.T @ Lm)

            H = J.T @ J + alpha * np.eye(self.ncells) + beta * (L.T @ L)
            H_lm = H + lm_damping * np.diag(np.diag(H) + 1e-8)

            try:
                dm = np.linalg.solve(H_lm, -grad)
            except np.linalg.LinAlgError:
                dm = np.linalg.lstsq(H_lm, -grad, rcond=None)[0]

            step = 1.0
            accepted = False
            for _ in range(20):
                m_new = m + step * dm
                if bounds is not None:
                    m_new = np.clip(m_new, bounds[0], bounds[1])
                pred_new = J @ m_new
                new_residual = data - pred_new
                Lm_new = L @ m_new
                new_cost = (
                    0.5 * np.dot(new_residual, new_residual)
                    + 0.5 * alpha * np.sum((m_new - ref) ** 2)
                    + 0.5 * beta * np.dot(Lm_new, Lm_new)
                )
                if new_cost < cost:
                    m = m_new
                    lm_damping = max(lm_damping * 0.5, 1e-8)
                    accepted = True
                    break
                step *= 0.5

            if not accepted:
                lm_damping = min(lm_damping * 2.0, 1e8)
                if lm_damping >= 1e8:
                    if verbose:
                        print("  Line search failed, stopping.")
                    break

        self.model_ = m
        self.predicted_ = J @ m
        return m
