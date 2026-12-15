"""System FORM against results published in the structural reliability literature.

Every case here has affine limit states in normal variables, so FORM is exact
and the system probability is a multivariate normal integral of the printed
component reliability indices and correlations. The published values were
obtained by their authors with their own integration or simulation, so they
are an external check on the topology reduction and the integration.

Where a published value is rounded or approximate, the tolerance follows the
printed digits, and the comment gives the exact value from one-dimensional
quadrature where it differs.
"""

from itertools import permutations

import numpy as np
import pytest
from scipy.stats import norm

import pystra as ra


def gaussian_components(beta, correlation):
    """Model and components with failure events Z_i <= -beta_i, corr(Z) = R."""
    beta = np.asarray(beta, dtype=float)
    lower = np.linalg.cholesky(np.asarray(correlation, dtype=float))
    n = len(beta)
    model = ra.StochasticModel()
    for j in range(n):
        model.add_variable(ra.Normal(f"U{j}", 0, 1))

    def margin(i):
        return lambda **u: beta[i] + sum(lower[i, j] * u[f"U{j}"] for j in range(i + 1))

    return model, [ra.Component(f"E{i + 1}", margin(i)) for i in range(n)]


def equicorrelated(n, rho):
    correlation = np.full((n, n), float(rho))
    np.fill_diagonal(correlation, 1.0)
    return correlation


def run(model, system):
    return ra.SystemFORM(model, system).run()


# Kang and Song (2010), Table 1: "exact" values by one-dimensional integration.
@pytest.mark.parametrize(
    "beta, published, rel",
    [
        (-3, 9.890e-1, 1e-3),
        (-2, 8.669e-1, 1e-3),
        (-1, 4.606e-1, 1e-3),
        (0, 9.091e-2, 1e-3),
        (1, 4.791e-3, 1e-3),
        (2, 5.658e-5, 2e-3),
        # SciPy's randomized integration scatters by about 0.2% (one standard
        # deviation) at this probability in ten dimensions.
        (3, 1.361e-7, 1e-2),
    ],
)
def test_kang_song_2010_parallel_ten_equicorrelated(beta, published, rel):
    model, components = gaussian_components([beta] * 10, equicorrelated(10, 0.5))
    result = run(model, ra.ParallelSystem(components))
    assert result.failure_probability == pytest.approx(published, rel=rel)


def test_kang_song_2010_link_set_system():
    """Kang and Song (2010), Sec. 3.1: E1 E2 (E3 u E4) E5, 10^8 MCS gives 0.673."""
    correlation = [
        [1.0, 0.8, 0.6, 0.4, 0.2],
        [0.8, 1.0, 0.8, 0.6, 0.4],
        [0.6, 0.8, 1.0, 0.8, 0.6],
        [0.4, 0.6, 0.8, 1.0, 0.8],
        [0.2, 0.4, 0.6, 0.8, 1.0],
    ]
    model, e = gaussian_components([-1.0] * 5, correlation)
    system = ra.ParallelSystem([e[0], e[1], ra.SeriesSystem([e[2], e[3]]), e[4]])
    assert run(model, system).failure_probability == pytest.approx(0.673, abs=5e-4)


def test_kang_song_2010_parallel_ten_general():
    """Kang and Song (2010), Sec. 3.5: 10^8 MCS gives 4.480e-3."""
    correlation = equicorrelated(10, 0.5)
    for i, j, rho in [(1, 5, 0.4), (2, 4, 0.4), (1, 7, 0.9), (2, 6, 0.9), (3, 5, 0.9)]:
        correlation[i - 1, j - 1] = correlation[j - 1, i - 1] = rho
    beta = [(4 * i - 22) / 9 for i in range(1, 11)]
    model, components = gaussian_components(beta, correlation)
    result = run(model, ra.ParallelSystem(components))
    # Sampling standard error of the published value is about 0.15%.
    assert result.failure_probability == pytest.approx(4.480e-3, rel=3e-3)


# Ditlevsen (1984), Tables 1 and 2: six-component series systems with
# rho_ij = lambda_i lambda_j. Quadrature puts four of the printed indices
# 0.001 to 0.002 from the exact values (for example 0.893 against 0.891).
DITLEVSEN_1984 = [
    (-3, -5.264, -4.977),
    (-2, -3.877, -3.690),
    (-1, -2.517, -2.458),
    (0, -1.190, -1.287),
    (1, 0.085, -0.176),
    (2, 1.303, 0.893),
    (3, 2.462, 1.932),
]


@pytest.mark.parametrize("beta, table_1, table_2", DITLEVSEN_1984)
def test_ditlevsen_1984_series_six(beta, table_1, table_2):
    lam = np.sqrt((13 - 2 * np.arange(1, 7)) / 12)
    correlation = np.outer(lam, lam)
    np.fill_diagonal(correlation, 1.0)
    shifted = beta + (2 * np.arange(1, 7) - 7) / 5
    for indices, published in (([beta] * 6, table_1), (shifted, table_2)):
        model, components = gaussian_components(indices, correlation)
        result = run(model, ra.SeriesSystem(components))
        assert result.beta == pytest.approx(published, abs=3e-3)


@pytest.mark.parametrize(
    "rho, published", [(0.0, 0.0174081), (0.4, 0.0149648), (0.8, 0.0077892)]
)
def test_zhang_1993_series_thirteen_equicorrelated(rho, published):
    """Zhang (1993), Example 2, Table 1: 13-bar truss, beta = 3."""
    model, components = gaussian_components([3.0] * 13, equicorrelated(13, rho))
    result = run(model, ra.SeriesSystem(components))
    # The printed value at rho = 0 is 5e-5 above the closed form 1 - Phi(3)^13.
    assert result.failure_probability == pytest.approx(published, rel=1e-4)


def test_zhang_1993_series_four_general():
    """Zhang (1993), Example 1: system reliability 0.6509."""
    correlation = np.eye(4)
    for i, j, rho in [
        (1, 2, 0.8550),
        (1, 3, 0.8075),
        (1, 4, 0.7600),
        (2, 3, 0.7650),
        (2, 4, 0.7200),
        (3, 4, 0.6800),
    ]:
        correlation[i - 1, j - 1] = correlation[j - 1, i - 1] = rho
    model, components = gaussian_components([0.6, 0.8, 1.0, 1.2], correlation)
    result = run(model, ra.SeriesSystem(components))
    assert 1 - result.failure_probability == pytest.approx(0.6509, abs=1e-4)


def test_zhao_zhong_ang_2007_series_four():
    """Zhao, Zhong and Ang (2007), Example 2: 9.8912e-3."""
    model, components = gaussian_components(
        [2.5, 2.5, 3.0, 3.5], equicorrelated(4, 0.86)
    )
    result = run(model, ra.SeriesSystem(components))
    assert result.failure_probability == pytest.approx(9.8912e-3, rel=1e-4)


def test_thoft_christensen_murotsu_1986_parallel_four():
    """Thoft-Christensen and Murotsu (1986), Example 4.1: about 1.36e-9."""
    correlation = [
        [1.00, 0.62, 0.91, 0.62],
        [0.62, 1.00, 0.58, 0.58],
        [0.91, 0.58, 1.00, 0.55],
        [0.62, 0.58, 0.55, 1.00],
    ]
    model, components = gaussian_components([3.57, 3.41, 4.24, 5.48], correlation)
    result = run(model, ra.ParallelSystem(components))
    # The book's 1.36e-9 is Hohenbichler's approximation; quadrature gives
    # 1.3637e-9 for the printed inputs.
    assert result.failure_probability == pytest.approx(1.36e-9, rel=5e-3)
    assert result.beta == pytest.approx(5.95, abs=5e-3)


def test_thoft_christensen_murotsu_1986_series_five():
    """Thoft-Christensen and Murotsu (1986), Example 3.8: 0.00107."""
    correlation = [
        [1.0, 0.8, 0.6, 0.0, 0.0],
        [0.8, 1.0, 0.4, 0.0, 0.0],
        [0.6, 0.4, 1.0, 0.1, 0.2],
        [0.0, 0.0, 0.1, 1.0, 0.7],
        [0.0, 0.0, 0.2, 0.7, 1.0],
    ]
    model, components = gaussian_components([3.5] * 5, correlation)
    result = run(model, ra.SeriesSystem(components))
    assert result.failure_probability == pytest.approx(1.07e-3, rel=5e-3)


def test_ang_tang_daniels_bundle_cut_sets():
    """Ang and Tang (1984), Example 7.9: three-wire brittle bundle, 0.0238.

    The bundle fails when, in some order of wire failures, the load exceeds
    three times the first strength, twice the second and the third: six cut
    sets of three affine components in four variables.
    """
    model = ra.StochasticModel()
    for k in (1, 2, 3):
        model.add_variable(ra.Normal(f"R{k}", 75.0, 11.25))
    model.add_variable(ra.Normal("T", 120.0, 30.0))

    def margin(a, k):
        return lambda **x: a * x[f"R{k}"] - x["T"]

    components = {
        f"{a}R{k}": ra.Component(f"{a}R{k}", margin(a, k))
        for a in (1, 2, 3)
        for k in (1, 2, 3)
    }
    cut_sets = [[f"3R{i}", f"2R{j}", f"1R{k}"] for i, j, k in permutations((1, 2, 3))]
    result = run(model, ra.CutSetSystem(cut_sets, components=components))
    # Direct simulation of the bundle with 2e7 samples gives 0.02385.
    assert result.failure_probability == pytest.approx(0.0238, abs=1e-4)


SONG_DER_KIUREGHIAN_BETA = -(100 / np.sqrt(3) - 200) / 40


def test_song_der_kiureghian_2003_truss_within_lp_bounds():
    """Song and Der Kiureghian (2003), Example 1: series truss of seven members."""
    r = np.array([0.90, 0.96, 0.91, 0.95, 0.92, 0.94, 0.93])
    correlation = np.outer(r, r)
    np.fill_diagonal(correlation, 1.0)
    model, components = gaussian_components([SONG_DER_KIUREGHIAN_BETA] * 7, correlation)
    result = run(model, ra.SeriesSystem(components))
    # Tri-component linear-programming bounds (paper, Tables 2 to 4).
    assert 0.631e-3 <= result.failure_probability <= 0.796e-3


@pytest.mark.parametrize(
    "rho, lower, upper",
    [
        (0.2, 1.3062e-3, 1.3063e-3),
        (0.4, 1.26e-3, 1.27e-3),
        (0.6, 1.12e-3, 1.16e-3),
        (0.8, 0.761e-3, 0.927e-3),
        (0.9, 0.514e-3, 0.720e-3),
    ],
)
def test_song_der_kiureghian_2003_equicorrelated_within_lp_bounds(rho, lower, upper):
    """Song and Der Kiureghian (2003), Example 1, equicorrelated variant."""
    model, components = gaussian_components(
        [SONG_DER_KIUREGHIAN_BETA] * 7, equicorrelated(7, rho)
    )
    result = run(model, ra.SeriesSystem(components))
    assert lower <= result.failure_probability <= upper


@pytest.mark.parametrize("beta, lower, upper", [(4, 3.74, 3.76), (5, 4.78, 4.80)])
def test_ditlevsen_1979_frame_within_bounds(beta, lower, upper):
    """Ditlevsen (1979), Example 2: three frame mechanisms in series."""
    r12, r13, r23 = np.sqrt(0.6), np.sqrt(0.4), np.sqrt(1 / 6)
    correlation = [[1, r12, r13], [r12, 1, r23], [r13, r23, 1]]
    model, components = gaussian_components([beta] * 3, correlation)
    result = run(model, ra.SeriesSystem(components))
    assert lower < result.beta < upper
