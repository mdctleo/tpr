# Verbatim copy of ../EULER/loaders/tdf.py (GIDSREP), so that PIKACHU fits and rebuilds TDFs with the
# same code as EULER and KAIROS/ORTHRUS. Do not edit here; change the EULER file and re-copy.
"""
tdf.py
======
Timing Distribution Function (TDF) of one provenance-graph edge, following
"Time Preserving Reduction of Provenance Graphs" (Sec. IV-B, IV-D, VI-A).

What is STORED per edge (the reduced-graph enhancement):
    comps : float64 array (K_e, 3)  rows = retained DPGMM components,
                                    columns = (w_k, mu_k, sigma_k)           [Eq. 17]
    rng   : float64 array (2,)      = (delta_min, delta_max), the edge's
                                    inter-arrival range needed by Eq. 18
float64 is required: inter-arrival means reach ~3e4 s while sigma can be
~1e-3 s, and float32 (24-bit mantissa) cannot place mu to within sigma.
K_e varies per edge (<= max_components, after keeping the heaviest components
that account for `retain` of the mixture weight, Sec. VI-A "Capturing TDFs").

What is RECONSTRUCTED at load time (constant-space feature vector, Sec. IV-D):
    f(x)   = sum_k w_k N(x | mu_k, sigma_k^2)                               [Eq. 17]
    g_i    = delta_min + (i-1)/(d-1) (delta_max - delta_min),  i = 1..d    [Eq. 18]
    v_i    = f(g_i)                                                         [Eq. 19]
    v_bar  = v / ||v||_1                                                    [Eq. 20]
Eq. 19-20 are evaluated in log space (log-sum-exp, then a softmax over the
grid), which equals v / ||v||_1 exactly in exact arithmetic but never
underflows when sigma_k is tiny and the grid is coarse.

Pickle schema written by compute_tdf_euler.py and read by loaders/load_cic.py:
    {
      'format'        : 'tdf_components_v1',
      'tdf_dict'      : {(src, dst): (comps, rng)},
      'counts'        : {(src, dst): n_inter_arrival_events},   # metadata only
      'kde_dim'       : 20,      # default d for reconstruction (override: --kde_dim)
      'max_components': 10, 'retain': 0.99, 'downsample': 50000,
      'tr_end', 'min_ts', 'n_edges_total', 'created'
    }
"""
import os

import numpy as np

FORMAT_TAG = 'tdf_components_v1'
LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)
DEFAULT_DIM = 20
DEFAULT_MAX_COMPONENTS = 10
DEFAULT_RETAIN = 0.99
DEFAULT_DOWNSAMPLE = 50_000


# ──────────────────────────────────────────────────────────────────
# Fitting (DPGMM via scikit-learn variational inference, paper Sec. V)
# ──────────────────────────────────────────────────────────────────

def truncate_components(weights, means, sigmas, retain=DEFAULT_RETAIN):
    """Keep the heaviest components whose cumulative weight reaches `retain`
    (Sec. VI-A), then renormalise the kept weights so f(x) stays a density."""
    w = np.asarray(weights, dtype=np.float64)
    m = np.asarray(means, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    order = np.argsort(-w, kind='stable')
    w, m, s = w[order], m[order], s[order]
    w = w / w.sum()
    cut = int(np.searchsorted(np.cumsum(w), retain, side='left')) + 1
    cut = max(1, min(cut, len(w)))
    w = w[:cut]
    return w / w.sum(), m[:cut], s[:cut]


def components_from_bgm(bgm, retain=DEFAULT_RETAIN):
    """(w, mu, sigma) of a fitted 1-D sklearn BayesianGaussianMixture after
    truncation. Works for covariance_type 'full' (K,1,1) and 'diag' (K,1)."""
    w = bgm.weights_
    mu = bgm.means_[:, 0]
    cov = np.asarray(bgm.covariances_).reshape(len(w), -1)[:, 0]
    sigma = np.sqrt(np.maximum(cov, np.finfo(np.float64).tiny))
    return truncate_components(w, mu, sigma, retain)


def fit_tdf(diffs, max_components=DEFAULT_MAX_COMPONENTS, retain=DEFAULT_RETAIN,
            downsample=DEFAULT_DOWNSAMPLE, random_state=42, max_iter=200):
    """Fit the TDF of one edge from its inter-arrival times `diffs`.

    Returns (comps float64 (K_e,3), rng float64 (2,), bgm).
    * delta_min / delta_max are taken from ALL diffs (the edge's observed range).
    * Edges with more than `downsample` inter-arrival events are randomly
      subsampled to `downsample` before fitting (Sec. V, Sec. VI-A: 50,000).
    * DPGMM: sklearn BayesianGaussianMixture with the Dirichlet-process prior.
      The upper bound k = `max_components`. All priors are scikit-learn's
      defaults AT n_components = k: the weight concentration prior default is
      1/n_components, so it is set explicitly to 1/k. This keeps the prior
      identical for every edge even when sklearn's requirement
      n_samples >= n_components forces n_components = min(k, n_samples) on
      short edges (extra components then receive ~0 weight and are removed by
      the retention step). Other priors (mean, mean precision, degrees of
      freedom, covariance) are left at their data-driven sklearn defaults.
    """
    from sklearn.mixture import BayesianGaussianMixture

    diffs = np.asarray(diffs, dtype=np.float64).ravel()
    if diffs.size == 0:
        raise ValueError('fit_tdf needs at least one inter-arrival time')
    dmin, dmax = float(diffs.min()), float(diffs.max())

    if downsample and diffs.size > downsample:
        rs = np.random.RandomState(random_state)
        keep = np.sort(rs.choice(diffs.size, downsample, replace=False))
        diffs = diffs[keep]

    nc = max(1, min(max_components, diffs.size))
    bgm = BayesianGaussianMixture(
        n_components=nc,
        covariance_type='full',
        weight_concentration_prior_type='dirichlet_process',
        weight_concentration_prior=1.0 / max_components,
        max_iter=max_iter,
        random_state=random_state,
        n_init=1,
    )
    bgm.fit(diffs.reshape(-1, 1))

    w, mu, sigma = components_from_bgm(bgm, retain)
    comps = np.stack([w, mu, sigma], axis=1).astype(np.float64)
    rng = np.array([dmin, dmax], dtype=np.float64)
    return comps, rng, bgm


# ──────────────────────────────────────────────────────────────────
# Incremental update (Sec. IV-C, Eq. 8-16): Gauss-Hermite points + weighted DPGMM
# ──────────────────────────────────────────────────────────────────

def _weighted_bgm_class():
    """BayesianGaussianMixture whose variational updates weight each point.

    Eq. 14-16: every data-dependent term is scaled by the point weight w_n, which
    equals replicating the point w_n times. In scikit-learn all data enter the
    updates through the sufficient statistics computed from the responsibilities
    in _initialize and _m_step, so multiplying the responsibilities by w_n there
    implements Eq. 14-16 exactly. The data-driven default priors (mean_prior =
    data mean, covariance_prior = data covariance) are passed explicitly as the
    WEIGHTED mean / covariance, i.e. the defaults of the replicated data.
    _compute_lower_bound is left unweighted; it only drives the stopping rule."""
    from sklearn.mixture import BayesianGaussianMixture
    from sklearn.mixture._gaussian_mixture import _estimate_gaussian_parameters

    class WeightedBGM(BayesianGaussianMixture):
        def fit_weighted(self, X, sample_weight):
            self._sw = np.asarray(sample_weight, dtype=np.float64).reshape(-1, 1)
            return self.fit(X)

        def _initialize(self, X, resp):
            super()._initialize(X, resp * self._sw)

        def _m_step(self, X, log_resp):
            nk, xk, sk = _estimate_gaussian_parameters(
                X, np.exp(log_resp) * self._sw, self.reg_covar, self.covariance_type)
            self._estimate_weights(nk)
            self._estimate_means(nk, xk)
            self._estimate_precisions(nk, xk, sk)

    return WeightedBGM


def gh_points(comps, n_obs, n_nodes=3):
    """Eq. 9-10: replace each component k by n_nodes Gauss-Hermite points
    x = sqrt(2) sigma_k t_i + mu_k with weight W_k * n_obs * w_i / sqrt(pi),
    so the points carry the n_obs observations the TDF represents (n=3 matches
    the mean and variance of each Gaussian exactly)."""
    t, gw = np.polynomial.hermite.hermgauss(n_nodes)
    c = np.asarray(comps, dtype=np.float64)
    W, mu, sigma = c[:, 0] / c[:, 0].sum(), c[:, 1], c[:, 2]
    x = (np.sqrt(2.0) * sigma[:, None] * t[None, :] + mu[:, None]).ravel()
    w = (W[:, None] * n_obs * (gw / np.sqrt(np.pi))[None, :]).ravel()
    return x, w


def fit_tdf_weighted(x, w, max_components=DEFAULT_MAX_COMPONENTS, retain=DEFAULT_RETAIN,
                     random_state=42, max_iter=200):
    """DPGMM on weighted points with the same settings as fit_tdf (prior 1/k,
    sklearn defaults otherwise, applied to the weighted data). Returns
    (comps (K_e,3) float64, bgm)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    w = np.asarray(w, dtype=np.float64).ravel()
    W = w.sum()
    m = float((w * x).sum() / W)
    var = float((w * (x - m) ** 2).sum() / max(W - 1.0, 1e-12))   # np.cov ddof=1 on replicated data
    nc = max(1, min(max_components, x.size))
    bgm = _weighted_bgm_class()(
        n_components=nc, covariance_type='full',
        weight_concentration_prior_type='dirichlet_process',
        weight_concentration_prior=1.0 / max_components,
        mean_prior=[m], covariance_prior=[[max(var, 1e-12)]],
        max_iter=max_iter, random_state=random_state, n_init=1)
    bgm.fit_weighted(x.reshape(-1, 1), w)
    wk, mu, sigma = components_from_bgm(bgm, retain)
    return np.stack([wk, mu, sigma], axis=1).astype(np.float64), bgm


def update_tdf(comps, rng, n_old, new_diffs, max_components=DEFAULT_MAX_COMPONENTS,
               retain=DEFAULT_RETAIN, random_state=42, max_iter=200, n_nodes=3):
    """Sec. IV-C: update a stored TDF with new inter-arrival times WITHOUT the old
    raw data: Gauss-Hermite points of the old components (weighted by the n_old
    observations they represent) + the new points (weight 1), refit.
    Returns (comps, rng, n_total)."""
    new = np.asarray(new_diffs, dtype=np.float64).ravel()
    xo, wo = gh_points(comps, n_old, n_nodes)
    x = np.concatenate([xo, new])
    w = np.concatenate([wo, np.ones(new.size)])
    c, _ = fit_tdf_weighted(x, w, max_components, retain, random_state, max_iter)
    r = np.array([min(float(rng[0]), float(new.min())), max(float(rng[1]), float(new.max()))])
    return c, r, int(n_old + new.size)


# ──────────────────────────────────────────────────────────────────
# Reconstruction (Eq. 17-20)
# ──────────────────────────────────────────────────────────────────

def tdf_grid(dmin, dmax, d=DEFAULT_DIM):
    """Eq. 18: d uniform points spanning [delta_min, delta_max]."""
    i = np.arange(d, dtype=np.float64)
    if d == 1:
        return np.array([float(dmin)])
    return float(dmin) + i / (d - 1) * (float(dmax) - float(dmin))


def tdf_log_density(x, comps):
    """log f(x) of Eq. 17 at points x, via log-sum-exp over components."""
    c = np.asarray(comps, dtype=np.float64)
    w, mu, sigma = c[:, 0], c[:, 1], c[:, 2]
    sigma = np.maximum(sigma, np.finfo(np.float64).tiny)
    w = np.maximum(w, np.finfo(np.float64).tiny)
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    z = (x - mu[None, :]) / sigma[None, :]
    log_terms = np.log(w)[None, :] - 0.5 * z * z - np.log(sigma)[None, :] - LOG_SQRT_2PI
    m = log_terms.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(log_terms - m).sum(axis=1, keepdims=True)))[:, 0]


def tdf_density(x, comps):
    """Eq. 17: f(x) = sum_k w_k N(x | mu_k, sigma_k^2)."""
    return np.exp(tdf_log_density(x, comps))


def tdf_vector(comps, rng, d=DEFAULT_DIM):
    """Eq. 18-20: l1-normalised density of the TDF on the edge's d-point grid.
    Returns float32 (d,), entries >= 0 and summing to 1."""
    g = tdf_grid(rng[0], rng[1], d)
    lv = tdf_log_density(g, comps)          # Eq. 19 in log space
    lv = lv - lv.max()
    v = np.exp(lv)
    return (v / v.sum()).astype(np.float32)  # Eq. 20


# ──────────────────────────────────────────────────────────────────
# Pickle helpers used by the loader / summariser
# ──────────────────────────────────────────────────────────────────

def is_tdf_pickle(raw):
    return isinstance(raw, dict) and raw.get('format') == FORMAT_TAG and 'tdf_dict' in raw


def reconstruction_dim(raw, kde_dim=None):
    """d used to rebuild vectors: explicit arg > EULER_KDE_DIM env > pickle default."""
    if kde_dim:
        return int(kde_dim)
    env = os.environ.get('EULER_KDE_DIM')
    if env:
        return int(env)
    return int(raw.get('kde_dim', DEFAULT_DIM))


def reconstruct_kde_dict(raw, kde_dim=None):
    """{(src, dst): float32 (d,)} rebuilt from the stored components."""
    d = reconstruction_dim(raw, kde_dim)
    return {e: tdf_vector(c, r, d) for e, (c, r) in raw['tdf_dict'].items()}


def storage_summary(raw):
    """Sizes of what is stored: components (3 numbers each) + 2 range numbers per edge."""
    td = raw['tdf_dict']
    n_edges = len(td)
    ks = np.array([c.shape[0] for c, _ in td.values()], dtype=np.int64)
    numbers = 3 * ks + 2
    bytes_stored = int(sum(c.nbytes + r.nbytes for c, r in td.values()))
    return {
        'n_edges': n_edges,
        'components_total': int(ks.sum()),
        'components_mean': float(ks.mean()) if n_edges else 0.0,
        'components_max': int(ks.max()) if n_edges else 0,
        'numbers_per_edge_mean': float(numbers.mean()) if n_edges else 0.0,
        'numbers_total': int(numbers.sum()),
        'bytes_stored': bytes_stored,                 # as stored (float64)
        'bytes_float32_equiv': int(numbers.sum()) * 4,
        'bytes_float64_equiv': int(numbers.sum()) * 8,
        'reconstruction_dim': int(raw.get('kde_dim', DEFAULT_DIM)),
        'histogram': {int(k): int((ks == k).sum()) for k in np.unique(ks)},
    }
