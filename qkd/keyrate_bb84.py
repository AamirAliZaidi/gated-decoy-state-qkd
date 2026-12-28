import numpy as np

NAMES = ["mu1", "mu2", "p1", "p2", "qx"]
BOUNDS = [(0.05, 2.0), (0.005, 1.0), (0.01, 0.99), (0.001, 0.9), (0.5, 0.9999)]
LN2 = np.log(2.0)


def h2(x):
    x = np.clip(np.asarray(x, dtype=float), 1e-300, 1.0 - 1e-16)
    return -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x)


def transmittance(L_km, alpha_db_km=0.2, eta_d=0.8):
    return eta_d * 10.0 ** (-alpha_db_km * np.asarray(L_km, dtype=float) / 10.0)


def key_rate(settings, L_km, Y0, ed, N, *, alpha_db_km=0.2, eta_d=0.8, f_ec=1.16,
             eps_sec=1e-7, eps_cor=1e-7, mu3=0.0, e0=0.5):
    x = np.asarray(settings, dtype=float)
    mu1, mu2, p1, p2, qx = (x[..., i] for i in range(5))
    L_km, Y0, ed, N = (np.asarray(v, dtype=float) for v in (L_km, Y0, ed, N))
    mu1, mu2, p1, p2, qx, L_km, Y0, ed, N = np.broadcast_arrays(mu1, mu2, p1, p2, qx, L_km, Y0, ed, N)
    mu3 = np.full_like(mu1, float(mu3))
    p3 = 1.0 - p1 - p2
    qz = 1.0 - qx
    eta = transmittance(L_km, alpha_db_km, eta_d)
    intensities = (mu1, mu2, mu3)
    probabilities = (p1, p2, p3)

    with np.errstate(all="ignore"):
        gains = [1.0 - (1.0 - Y0) * np.exp(-eta * m) for m in intensities]
        errors = [e0 * Y0 + ed * (1.0 - np.exp(-eta * m)) for m in intensities]
        n_x = [N * qx**2 * p * g for p, g in zip(probabilities, gains)]
        n_z = [N * qz**2 * p * g for p, g in zip(probabilities, gains)]
        m_x = [N * qx**2 * p * e for p, e in zip(probabilities, errors)]
        m_z = [N * qz**2 * p * e for p, e in zip(probabilities, errors)]
        n_x_total, n_z_total, m_x_total, m_z_total = sum(n_x), sum(n_z), sum(m_x), sum(m_z)
        log_term = np.log(21.0 / eps_sec)

        def count_bounds(counts, total):
            deviation = np.sqrt(0.5 * total * log_term)
            upper = [np.exp(m) / p * (c + deviation) for m, p, c in zip(intensities, probabilities, counts)]
            lower = [np.exp(m) / p * (c - deviation) for m, p, c in zip(intensities, probabilities, counts)]
            return [np.maximum(v, 0.0) for v in lower], upper

        tau0 = sum(np.exp(-m) * p for m, p in zip(intensities, probabilities))
        tau1 = sum(np.exp(-m) * m * p for m, p in zip(intensities, probabilities))

        def vacuum_and_single_photon(counts, total):
            lower, upper = count_bounds(counts, total)
            s0 = tau0 * (mu2 * lower[2] - mu3 * upper[1]) / (mu2 - mu3)
            s0 = np.maximum(s0, 0.0)
            s1 = (tau1 * mu1 * (lower[1] - upper[2] - (mu2**2 - mu3**2) / mu1**2 * (upper[0] - s0 / tau0))
                  / (mu1 * (mu2 - mu3) - mu2**2 + mu3**2))
            return s0, np.maximum(s1, 0.0)

        s0_x, s1_x = vacuum_and_single_photon(n_x, n_x_total)
        _, s1_z = vacuum_and_single_photon(n_z, n_z_total)

        m_lower, m_upper = count_bounds(m_z, m_z_total)
        v1_z = np.maximum(tau1 * (m_upper[1] - m_lower[2]) / (mu2 - mu3), 0.0)
        b = np.clip(v1_z / np.where(s1_z > 0, s1_z, 1.0), 1e-12, 0.5)
        c, d = np.where(s1_z > 0, s1_z, 1.0), np.where(s1_x > 0, s1_x, 1.0)
        inner = (c + d) / (c * d * (1.0 - b) * b) * (21.0 / eps_sec) ** 2
        gamma = np.sqrt((c + d) * (1.0 - b) * b / (c * d * LN2) * np.log2(np.maximum(inner, 1.0)))
        phase_error = np.minimum(b + gamma, 0.5)

        leakage = n_x_total * f_ec * h2(m_x_total / n_x_total)
        length = (s0_x + s1_x * (1.0 - h2(phase_error)) - leakage
                  - 6.0 * np.log2(21.0 / eps_sec) - np.log2(2.0 / eps_cor))
        rate = np.maximum(np.floor(length), 0.0) / N
        valid = ((mu1 > mu2 + mu3) & (mu2 > mu3) & (mu3 >= 0) & (p1 > 0) & (p2 > 0) & (p3 > 0)
                 & (qx > 0) & (qx < 1) & (s1_x > 0) & (s1_z > 0) & np.isfinite(rate))
        rate = np.where(valid, rate, 0.0)
    return rate if rate.ndim else float(rate)
