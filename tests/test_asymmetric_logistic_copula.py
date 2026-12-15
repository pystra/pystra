"""Asymmetric logistic copula: identities, mpmath references, sampler and FORM."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import gumbel_r, kendalltau, kstest, norm, spearmanr

import pystra as ra

AL = ra.AsymmetricLogisticCopula
PARAMETERS = [
    (0.5, 0.8, 0.4),
    (0.05, 0.99, 0.05),
    (0.95, 0.3, 0.8),
    (0.3, 1.0, 0.6),
    (0.7, 0.15, 0.85),
    (0.02, 1.0, 1.0),
    (0.001, 0.9, 0.8),
]
LEVELS = np.array([1e-12, 1e-6, 0.01, 0.3, 0.5, 0.9, 1 - 1e-6, 1 - 1e-12])
GRID = np.array([(u, v) for u in LEVELS for v in LEVELS])
REFERENCE = json.loads(
    (Path(__file__).parent / "data/asymmetric_logistic_reference.json").read_text()
)
SEED = 20261214


def gumbel(mean, std):
    scale = std * np.sqrt(6) / np.pi
    return gumbel_r(loc=mean - np.euler_gamma * scale, scale=scale)


@pytest.mark.parametrize("parameters", PARAMETERS)
def test_margins_and_boundary(parameters):
    cop = AL(*parameters)
    u = LEVELS
    one, zero = np.ones_like(u), np.zeros_like(u)
    np.testing.assert_allclose(cop.cdf(np.column_stack([u, one])), u, rtol=1e-15)
    np.testing.assert_allclose(cop.cdf(np.column_stack([one, u])), u, rtol=1e-15)
    np.testing.assert_array_equal(cop.cdf(np.column_stack([u, zero])), 0)
    np.testing.assert_array_equal(cop.cdf(np.column_stack([zero, u])), 0)
    assert cop.cdf([1, 1]) == 1 and cop.cdf([0, 0]) == 0


@pytest.mark.parametrize("parameters", PARAMETERS)
def test_frechet_bounds_and_tail_dependence(parameters):
    # Extreme-value copulas are positive quadrant dependent: uv <= C <= min(u, v).
    cop = AL(*parameters)
    c = cop.cdf(GRID)
    assert np.all(c >= np.prod(GRID, axis=1) * (1 - 1e-13))
    assert np.all(c <= np.min(GRID, axis=1) * (1 + 1e-13))
    assert 0 <= cop.upper_tail_dependence <= min(parameters[1:])


@pytest.mark.parametrize("parameters", PARAMETERS)
def test_max_stability_and_diagonal(parameters):
    # C(u^k, v^k) = C(u, v)^k, and C(u, u) = u^(2 A(1/2)) = u^(2 - lambda_U).
    cop = AL(*parameters)
    p = GRID[np.all((GRID >= 1e-6) & (GRID <= 0.9), axis=1)]
    for k in (0.5, 2.0, 7.3):
        np.testing.assert_allclose(
            np.log(cop.cdf(p**k)), k * np.log(cop.cdf(p)), rtol=1e-12
        )
    u = LEVELS[:-2]
    np.testing.assert_allclose(
        np.log(cop.cdf(np.column_stack([u, u]))),
        (2 - cop.upper_tail_dependence) * np.log(u),
        rtol=1e-12,
    )


@pytest.mark.parametrize("parameters", PARAMETERS)
def test_exchange_identity(parameters):
    alpha, t1, t2 = parameters
    cop, swapped = AL(alpha, t1, t2), AL(alpha, t2, t1)
    flipped = GRID[:, ::-1]
    np.testing.assert_allclose(cop.cdf(GRID), swapped.cdf(flipped), rtol=1e-12)
    interior = (GRID > 0) & (GRID < 1)
    assert interior.all()
    np.testing.assert_allclose(
        cop.logpdf(GRID), swapped.logpdf(flipped), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        cop.rosenblatt(GRID, [0, 1]),
        swapped.rosenblatt(flipped, [1, 0])[:, ::-1],
        rtol=1e-13,
    )


def test_hand_values():
    # alpha = 1/2, t1 = 1, t2 = 1/2, u = e^-1, v = e^-2: V = 1 + sqrt(2).
    cop = AL(0.5, 1.0, 0.5)
    p = np.exp([-1.0, -2.0])
    assert np.ndim(cop.cdf(p)) == 0
    assert cop.cdf(p) == pytest.approx(np.exp(-(1 + np.sqrt(2))), rel=1e-14)
    assert cop.rosenblatt(p)[1] == pytest.approx(
        np.exp(-np.sqrt(2)) / np.sqrt(2), rel=1e-14
    )
    assert cop.pdf(p) == pytest.approx(
        np.exp(2 - np.sqrt(2)) * (0.25 + 0.75 / np.sqrt(2)), rel=1e-14
    )
    # The parameters are attached to their variables.
    assert AL(0.5, 0.5, 1.0).cdf(p) == pytest.approx(
        np.exp(-(1 + np.sqrt(17)) / 2), rel=1e-14
    )


@pytest.mark.parametrize("parameters", [(1, 0.5, 0.7), (0.4, 0, 0.7), (0.4, 0.5, 0)])
def test_independence_cases(parameters):
    cop = AL(*parameters)
    np.testing.assert_allclose(cop.cdf(GRID), np.prod(GRID, axis=1), rtol=1e-15)
    np.testing.assert_array_equal(cop.logpdf(GRID), 0)
    for order in ([0, 1], [1, 0]):
        np.testing.assert_array_equal(cop.rosenblatt(GRID, order), GRID)
        np.testing.assert_array_equal(cop.inverse_rosenblatt(GRID, order), GRID)
    assert cop.kendall_tau == 0 and cop.upper_tail_dependence == 0


@pytest.mark.parametrize("alpha", [0.9, 0.5, 0.1])
def test_logistic_reduction(alpha):
    # t1 = t2 = 1 is the Gumbel-Hougaard copula with theta = 1 / alpha.
    cop = AL(alpha, 1.0, 1.0)
    theta = 1 / alpha
    p = np.random.default_rng(SEED).uniform(1e-6, 1 - 1e-6, (500, 2))
    u, v = p.T
    x, y = -np.log(u), -np.log(v)
    s = x**theta + y**theta
    c = np.exp(-(s ** (1 / theta)))
    conditional = c * x ** (theta - 1) * s ** (1 / theta - 1) / u
    density = (
        c
        * (x * y) ** (theta - 1)
        * s ** (2 / theta - 2)
        * (1 + (theta - 1) * s ** (-1 / theta))
        / (u * v)
    )
    np.testing.assert_allclose(cop.cdf(p), c, rtol=1e-13)
    np.testing.assert_allclose(cop.rosenblatt(p)[:, 1], conditional, rtol=1e-12)
    np.testing.assert_allclose(cop.pdf(p), density, rtol=1e-12)
    assert cop.kendall_tau == pytest.approx(1 - alpha, abs=1e-12)
    assert cop.upper_tail_dependence == pytest.approx(2 - 2**alpha, rel=1e-14)


@pytest.mark.parametrize("parameters", [(0.5, 0.8, 0.4), (0.95, 0.3, 0.8)])
def test_derivatives_are_consistent(parameters):
    # Conditional = integral of the density = dC/du; it integrates to the margin.
    cop = AL(*parameters)
    u, v, h = 0.3, 0.6, 1e-6
    conditional = cop.rosenblatt([u, v])[1]
    assert conditional == pytest.approx(
        quad(lambda s: cop.pdf([u, s]), 0, v, epsabs=1e-13)[0], rel=1e-9
    )
    assert conditional == pytest.approx(
        (cop.cdf([u + h, v]) - cop.cdf([u - h, v])) / (2 * h), rel=1e-7
    )
    margin = quad(lambda s: cop.rosenblatt([s, v])[1], 0, 1, epsabs=1e-12)[0]
    assert margin == pytest.approx(v, abs=1e-9)


@pytest.mark.parametrize(
    "case", REFERENCE["kendall_tau"], ids=lambda c: f"{c['alpha']}-{c['t1']}-{c['t2']}"
)
def test_kendall_tau_against_mpmath(case):
    cop = AL(case["alpha"], case["t1"], case["t2"])
    assert cop.kendall_tau == pytest.approx(float(case["tau"]), rel=1e-12)


@pytest.mark.parametrize("alpha", [1e-3, 1e-4, 1e-5])
def test_kendall_tau_near_comonotone(alpha):
    # Logistic case: tau = 1 - alpha, with the curvature within a few alpha.
    assert AL(alpha, 1.0, 1.0).kendall_tau == pytest.approx(1 - alpha, abs=1e-12)


@pytest.mark.parametrize("parameters", [(0.5, 0.8, 0.4), (0.05, 0.99, 0.05)])
def test_kendall_tau_against_sample(parameters):
    cop = AL(*parameters)
    sample = cop.rvs(50000, seed=SEED)
    assert kendalltau(*sample.T).statistic == pytest.approx(cop.kendall_tau, abs=0.01)


@pytest.mark.parametrize("parameters", PARAMETERS)
@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_inverse_conditional_in_normal_scores(parameters, order):
    # Independent normal scores -> copula -> back, over [-8, 5]^2.
    cop = AL(*parameters)
    z = np.linspace(-8, 5, 27)
    scores = np.array([(a, b) for a in z for b in z])
    dependent = cop.inverse_rosenblatt(norm.cdf(scores), order)
    error = np.abs(norm.ppf(cop.rosenblatt(dependent, order)) - scores).max(axis=1)
    # Storing the solved coordinate rounds it to a neighbouring double. That
    # moves its conditional probability by the copula density times the
    # spacing of doubles, and its normal score by that over the normal density.
    # In the upper corner, where doubles near 1 are 1.1e-16 apart, this limits
    # the error rather than the solver, and differs between CPUs.
    j = order[1]
    rounding = np.spacing(dependent[:, j]) * cop.pdf(dependent) / norm.pdf(scores[:, j])
    assert np.all(error <= 1e-8 + 4 * rounding)


@pytest.mark.parametrize("parameters", PARAMETERS)
def test_conditional_roundtrip_away_from_upper_corner(parameters):
    # Points drawn from the copula, so that its density there is not small.
    cop = AL(*parameters)
    p = cop.rvs(200, seed=SEED)
    p = p[p.max(axis=1) <= 0.99]
    recovered = cop.inverse_rosenblatt(cop.rosenblatt(p))
    # As for Frank: rounding of the conditional probability is amplified where
    # its derivative with respect to the second coordinate is small.
    tolerance = 1e-13 + 5 * np.finfo(float).eps / cop.pdf(p)
    assert np.all(np.abs(recovered - p) <= tolerance[:, None])


@pytest.mark.parametrize(
    "arguments, message",
    [
        ((0, 0.5, 0.5), "alpha"),
        ((-0.1, 0.5, 0.5), "alpha"),
        ((1.1, 0.5, 0.5), "alpha"),
        ((np.nan, 0.5, 0.5), "alpha"),
        ((0.5, -0.1, 0.5), "t1"),
        ((0.5, 1.1, 0.5), "t1"),
        ((0.5, np.inf, 0.5), "t1"),
        ((0.5, 0.5, -0.1), "t2"),
        ((0.5, 0.5, np.nan), "t2"),
    ],
)
def test_validation(arguments, message):
    with pytest.raises(ValueError, match=message):
        AL(*arguments)


def test_parameters_are_read_only():
    cop = AL(alpha=0.4, t1=0.5, t2=0.7)
    assert (cop.alpha, cop.t1, cop.t2) == (0.4, 0.5, 0.7)
    with pytest.raises(AttributeError):
        cop.alpha = 0.9


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda c: str(c["alpha"]))
def test_mpmath_reference_values(case):
    cop = AL(case["alpha"], case["t1"], case["t2"])
    points = case["points"]
    p = np.array([(float.fromhex(r["u"]), float.fromhex(r["v"])) for r in points])
    log_cdf, log_conditional, log_density = (
        np.array([float(r[key]) for r in points])
        for key in ("log_cdf", "log_conditional", "log_density")
    )
    shown = log_cdf > np.log(1e-300)
    np.testing.assert_allclose(cop.cdf(p)[shown], np.exp(log_cdf[shown]), rtol=1e-12)
    shown = log_conditional > np.log(1e-300)
    np.testing.assert_allclose(
        cop.rosenblatt(p)[shown, 1], np.exp(log_conditional[shown]), rtol=1e-12
    )
    np.testing.assert_allclose(cop.logpdf(p), log_density, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("parameters", [(0.5, 0.8, 0.4), (0.05, 0.99, 0.05)])
def test_sampler(parameters):
    cop = AL(*parameters)
    n = 20000
    sample = cop.rvs(n, seed=SEED)
    assert sample.shape == (n, 2)
    np.testing.assert_array_equal(sample, cop.rvs(n, seed=SEED))
    assert cop.rvs(0).shape == (0, 2)
    for k in range(2):
        assert kstest(sample[:, k], "uniform").pvalue > 1e-3
    # Kendall distribution of C(U, V) for extreme-value copulas.
    tau = cop.kendall_tau
    assert (
        kstest(cop.cdf(sample), lambda w: w - (1 - tau) * w * np.log(w)).pvalue > 1e-3
    )
    # Joint exceedance at finite levels: 1 - 2q + q^(2 - lambda_U).
    for q in (0.9, 0.99):
        exact = 1 - 2 * q + q ** (2 - cop.upper_tail_dependence)
        observed = np.mean(np.all(sample > q, axis=1))
        assert abs(observed - exact) < 5 * np.sqrt(exact * (1 - exact) / n)
    # The Rosenblatt map makes the sample independent and uniform.
    for order in ([0, 1], [1, 0]):
        whitened = cop.rosenblatt(sample, order)
        assert kstest(whitened[:, order[1]], "uniform").pvalue > 1e-3
        assert spearmanr(whitened[:, 0], whitened[:, 1]).pvalue > 1e-3


def test_form_independence_is_exact():
    joint = ra.JointDistribution(
        [ra.Normal("X", 0, 1), ra.Normal("Y", 0, 1)], AL(1.0, 0.5, 0.7)
    )
    for order in ([0, 1], [1, 0]):
        result = ra.FORM(
            ra.StochasticModel(joint),
            ra.LimitState(lambda X, Y: 3 - X - Y),
            options=ra.FORMOptions(transform="rosenblatt", rosenblatt_order=order),
        ).run()
        assert result.beta == pytest.approx(3 / np.sqrt(2), rel=1e-10)


def _gumbel_load_model():
    return ra.StochasticModel(
        ra.JointDistribution(
            [ra.Gumbel("X1", 10, 2), ra.Gumbel("X2", 8, 3)], AL(0.5, 0.8, 0.4)
        )
    )


def _exact_failure_probability(r):
    # P(X1 + X2 > r) = int f1(x) [1 - C(F2(r - x) | F1(x))] dx, with the
    # conditional CDF written here from V_x rather than taken from the class.
    alpha, t1, t2 = 0.5, 0.8, 0.4
    m1, m2 = gumbel(10, 2), gumbel(8, 3)

    def conditional(u, v):
        x, y = -np.log(u), -np.log(v)
        m = (t1 * x) ** (1 / alpha) + (t2 * y) ** (1 / alpha)
        exponent = (1 - t1) * x + (1 - t2) * y + m**alpha
        v_x = (1 - t1) + t1 ** (1 / alpha) * x ** (1 / alpha - 1) * m ** (alpha - 1)
        return np.exp(x - exponent) * v_x

    # Beyond the upper limit F2(r - x) < 1e-14 and the bracket is one.
    lower, upper = m1.ppf(1e-14), r - m2.ppf(1e-14)
    body = quad(
        lambda x: m1.pdf(x) * (1 - conditional(m1.cdf(x), m2.cdf(r - x))),
        lower,
        upper,
        limit=400,
        epsabs=1e-14,
        epsrel=1e-10,
    )[0]
    return body + m1.sf(upper)


def test_form_orders_against_exact_failure_probability():
    # The copula fixes the joint law; the conditioning order changes the
    # normal-space surface that FORM linearizes, so the two betas differ.
    exact = _exact_failure_probability(34.0)
    assert exact == pytest.approx(4.738532e-3, rel=1e-6)
    betas = {}
    for order in ([0, 1], [1, 0]):
        result = ra.FORM(
            _gumbel_load_model(),
            ra.LimitState(lambda X1, X2: 34.0 - X1 - X2),
            options=ra.FORMOptions(transform="rosenblatt", rosenblatt_order=order),
        ).run()
        betas[tuple(order)] = result.beta
    assert betas[0, 1] == pytest.approx(2.600499, abs=2e-6)
    assert betas[1, 0] == pytest.approx(2.473378, abs=2e-6)
    assert norm.sf(betas[0, 1]) == pytest.approx(exact, rel=0.02)
    assert norm.sf(betas[1, 0]) == pytest.approx(exact, rel=0.45)


def test_monte_carlo_integrates_original_event():
    exact = _exact_failure_probability(26.0)
    n = 2500
    mc = ra.CrudeMonteCarlo(
        _gumbel_load_model(),
        ra.LimitState(lambda X1, X2: 26.0 - X1 - X2),
        options=ra.SimulationOptions(n_samples=n, target_cov=0),
        rng=SEED,
    )
    result = mc.run()
    assert abs(result.failure_probability - exact) < 5 * np.sqrt(
        exact * (1 - exact) / n
    )
