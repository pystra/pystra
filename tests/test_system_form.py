"""Analytical probability benchmarks for component-based system FORM."""

import numpy as np
import pytest
from scipy.stats import norm
import pystra as ra


def model2(rho=0):
    model = ra.StochasticModel()
    model.add_variable(ra.Normal("X", 0, 1))
    model.add_variable(ra.Normal("Y", 0, 1))
    model.set_correlation([[1, rho], [rho, 1]])
    return model


def model3():
    model = ra.StochasticModel()
    for name in ("X", "Y", "Z"):
        model.add_variable(ra.Normal(name, 0, 1))
    return model


@pytest.mark.parametrize("kind", [ra.SeriesSystem, ra.ParallelSystem])
@pytest.mark.parametrize("beta", [2.0, 3.0, 8.0])
def test_independent_exact(kind, beta):
    system = kind(
        [ra.Component("x", lambda X: beta - X), ra.Component("y", lambda Y: beta - Y)]
    )
    analysis = ra.SystemFORM(model2(), system)
    analysis.run()
    p = norm.sf(beta)
    exact = 2 * p - p * p if kind is ra.SeriesSystem else p * p
    assert analysis._Pf == pytest.approx(exact, rel=1e-6, abs=0)
    assert analysis._beta == pytest.approx(-norm.ppf(exact), rel=1e-6)
    np.testing.assert_allclose(analysis._correlation, np.eye(2), atol=1e-12)
    assert all(f._converged for f in analysis._component_results.values())


@pytest.mark.parametrize("kind", [ra.SeriesSystem, ra.ParallelSystem])
@pytest.mark.parametrize("rho", [-0.7, 0.6])
def test_correlated_orthant(kind, rho):
    # P(X>0,Y>0) = 1/4 + asin(rho)/(2*pi).
    system = kind([ra.Component("x", lambda X: -X), ra.Component("y", lambda Y: -Y)])
    analysis = ra.SystemFORM(model2(rho), system)
    analysis.run()
    joint = 0.25 + np.arcsin(rho) / (2 * np.pi)
    exact = 1 - joint if kind is ra.SeriesSystem else joint
    assert analysis._Pf == pytest.approx(exact, abs=2e-7)
    assert analysis._correlation[0, 1] == pytest.approx(rho)


@pytest.mark.parametrize("kind", [ra.SeriesSystem, ra.ParallelSystem])
@pytest.mark.parametrize("opposing", [False, True])
def test_singular_component_directions(kind, opposing):
    system = kind(
        [
            ra.Component("a", lambda X: 3 - X),
            ra.Component("b", lambda X: 3 + X if opposing else 4 - X),
        ]
    )
    analysis = ra.SystemFORM(model2(), system)
    analysis.run()
    if opposing:
        exact = 2 * norm.sf(3) if kind is ra.SeriesSystem else 0
    else:
        exact = norm.sf(3) if kind is ra.SeriesSystem else norm.sf(4)
    assert analysis._Pf == pytest.approx(exact, abs=1e-12)


def test_shared_components_nested_and_rescaling():
    a = ra.Component("a", lambda X: 2 - X)
    b = ra.Component("b", lambda X, Y: 3 - (X + Y) / np.sqrt(2))
    s = ra.SeriesSystem([a, ra.SeriesSystem([a, b])])
    baseline = ra.SystemFORM(model2(), s)
    baseline.run()
    scaled = ra.SystemFORM(
        model2(),
        ra.SeriesSystem(
            [
                ra.Component("a", lambda X: 1000 * (2 - X)),
                ra.Component("b", lambda X, Y: 0.01 * (3 - (X + Y) / np.sqrt(2))),
            ]
        ),
    )
    scaled.run()
    assert len(baseline._component_results) == 2
    assert baseline._Pf == pytest.approx(scaled._Pf, rel=1e-5)
    assert baseline._correlation[0, 1] == pytest.approx(1 / np.sqrt(2))


def test_single_component_and_full_order_ddm():
    model = model2()
    options = ra.FORMOptions(differentiation="ddm")

    def component(X):
        return 3 - X, np.array([[-1.0], [0.0]])

    analysis = ra.SystemFORM(
        model,
        ra.SeriesSystem([ra.Component("a", component)]),
        options=options,
    )
    analysis.run()
    assert analysis._Pf == pytest.approx(norm.sf(3))


def test_nonconvergence_invalidates_system_and_rerun():
    system = ra.SeriesSystem([ra.Component("a", lambda X: 3 - X)])
    analysis = ra.SystemFORM(model2(), system)
    analysis.run()
    analysis.options = ra.FORMOptions(max_iterations=1)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        with pytest.raises(RuntimeError, match="Component 'a'.*did not converge"):
            analysis.run()
    assert not analysis._results_valid
    assert analysis._Pf is None


def test_zero_gradient_rejected():
    analysis = ra.SystemFORM(
        model2(),
        ra.SeriesSystem([ra.Component("a", lambda X: X * 0 + 1)]),
    )
    with pytest.raises(RuntimeError, match="nonzero finite gradient"):
        analysis.run()
    assert not analysis._results_valid


def test_unrecognized_topology_rejected():
    class Custom(ra.SeriesSystem):
        pass

    a = ra.Component("a", lambda X: X)
    with pytest.raises(TypeError, match="does not recognize"):
        ra.SystemFORM(model2(), Custom([a]))
    with pytest.raises(TypeError, match="does not recognize"):
        ra.SystemFORM(model2(), ra.SeriesSystem([Custom([a])]))
    with pytest.raises(TypeError, match="system of components"):
        ra.SystemFORM(model2(), a)


def independent3(beta=1.0):
    return {
        "a": ra.Component("a", lambda X: beta - X),
        "b": ra.Component("b", lambda Y: beta - Y),
        "c": ra.Component("c", lambda Z: beta - Z),
    }


def test_mixed_topology_exact_independent():
    c = independent3()
    p = norm.sf(1)
    system = ra.SeriesSystem([ra.ParallelSystem([c["a"], c["b"]]), c["c"]])
    result = ra.SystemFORM(model3(), system).run()
    assert result.failure_probability == pytest.approx(p + p * p - p**3, rel=1e-6)
    lower, upper = result.bounds
    assert lower <= result.failure_probability * (1 + 1e-9)
    assert upper >= result.failure_probability * (1 - 1e-9)


def test_cut_set_exact_shared_component():
    system = ra.CutSetSystem([["a", "b"], ["a", "c"]], components=independent3())
    result = ra.SystemFORM(model3(), system).run()
    p = norm.sf(1)
    assert result.failure_probability == pytest.approx(2 * p * p - p**3, rel=1e-6)
    # Two cut-set events: the Ditlevsen bounds are exact.
    assert result.bounds == pytest.approx((2 * p * p - p**3,) * 2, rel=1e-6)


def test_tie_set_and_k_of_n_exact_independent():
    c = independent3()
    p = norm.sf(1)
    tie = ra.TieSetSystem([["a", "b"], ["c"]], components=c)
    result = ra.SystemFORM(model3(), tie).run()
    assert result.failure_probability == pytest.approx((2 * p - p * p) * p, rel=1e-6)
    two_of_three = ra.KOfNSystem(list(c.values()), k=2)
    result = ra.SystemFORM(model3(), two_of_three).run()
    assert result.failure_probability == pytest.approx(
        3 * p * p * (1 - p) + p**3, rel=1e-6
    )


def test_absorbed_component_does_not_change_the_event():
    c = independent3()
    system = ra.SeriesSystem([c["a"], ra.ParallelSystem([c["a"], c["b"]])])
    result = ra.SystemFORM(model3(), system).run()
    assert result.failure_probability == pytest.approx(norm.sf(1), rel=1e-12)
    assert set(result.component_results) == {"a", "b"}


def test_song_der_kiureghian_cantilever_bar_cut_sets():
    """Song and Der Kiureghian (2003), Example 3: affine, so FORM is exact."""
    model = ra.StochasticModel()
    # This assignment reproduces the paper's Table 5.
    model.add_variable(ra.Normal("M", 1000.0, 300.0))
    model.add_variable(ra.Normal("T", 110.0, 20.0))
    model.add_variable(ra.Normal("X", 150.0, 30.0))
    model.add_variable(ra.Constant("L", 5.0))
    components = {
        "E1": ra.Component("E1", lambda T, X: T - 5.0 * X / 16.0),
        "E2": ra.Component("E2", lambda M, L, X: M - L * X),
        "E3": ra.Component("E3", lambda M, L, X: M - 3.0 * L * X / 8.0),
        "E4": ra.Component("E4", lambda M, L, X: M - L * X / 3.0),
        "E5": ra.Component("E5", lambda M, L, T, X: M + 2.0 * L * T - L * X),
    }
    cut_sets = [["E1", "E2"], ["E3", "E4"], ["E3", "E5"]]
    result = ra.SystemFORM(
        model, ra.CutSetSystem(cut_sets, components=components)
    ).run()

    # Bicomponent linear-programming bounds: 7.74855152e-3 to 7.74855155e-3.
    assert result.failure_probability == pytest.approx(7.7485515e-3, rel=1e-5)
    assert result.bounds[0] <= 7.74855152e-3 <= 7.74855155e-3 <= result.bounds[1]
    table_5 = np.zeros((5, 5))
    table_5[np.triu_indices(5)] = [
        *[2.13e-3, 9.39e-4, 3.68e-5, 2.60e-5, 6.85e-5],
        *[2.28e-1, 9.27e-3, 6.83e-3, 2.73e-4],
        *[9.27e-3, 6.83e-3, 2.41e-4],
        *[6.83e-3, 2.27e-4],
        *[2.73e-4],
    ]
    table_5 = np.maximum(table_5, table_5.T)
    np.testing.assert_allclose(result.intersections, table_5, rtol=3e-3)

    # The same event written as tie sets
    tie_sets = [["E1", "E3"], ["E1", "E4", "E5"], ["E2", "E3"], ["E2", "E4", "E5"]]
    tie = ra.SystemFORM(model, ra.TieSetSystem(tie_sets, components=components)).run()
    assert tie.failure_probability == pytest.approx(
        result.failure_probability, rel=1e-5
    )


@pytest.mark.parametrize("rho", [0.3, 0.9])
def test_three_adjacent_of_five_against_conditional_reference(rho):
    # Scores sqrt(rho)*W + sqrt(1-rho)*V_i are independent given W, so the
    # event "any three adjacent components fail" is a one-dimensional
    # integral of a sum over the 32 component states.
    import itertools
    from scipy.integrate import quad

    betas = np.array([2.0, 2.2, 2.5, 2.1, 1.9])
    model = ra.StochasticModel()
    for name in ("W", "V0", "V1", "V2", "V3", "V4"):
        model.add_variable(ra.Normal(name, 0, 1))

    def score(i):
        return lambda **x: betas[i] - (
            np.sqrt(rho) * x["W"] + np.sqrt(1 - rho) * x[f"V{i}"]
        )

    components = {f"g{i}": ra.Component(f"g{i}", score(i)) for i in range(5)}
    system = ra.CutSetSystem(
        [[f"g{j}" for j in range(i, i + 3)] for i in range(3)], components=components
    )
    result = ra.SystemFORM(model, system).run()

    states = [
        state
        for state in itertools.product([False, True], repeat=5)
        if any(all(state[i : i + 3]) for i in range(3))
    ]

    def integrand(w):
        p = norm.sf((betas - np.sqrt(rho) * w) / np.sqrt(1 - rho))
        return norm.pdf(w) * sum(np.prod(np.where(state, p, 1 - p)) for state in states)

    reference = quad(integrand, -9, 9, epsabs=0, epsrel=1e-11, limit=200)[0]
    assert result.failure_probability == pytest.approx(reference, rel=1e-3)
    lower, upper = result.bounds
    assert lower * (1 - 1e-3) <= reference <= upper * (1 + 1e-3)
    np.testing.assert_allclose(
        result.correlation, rho + (1 - rho) * np.eye(5), atol=1e-8
    )


@pytest.mark.parametrize("eps", [0.02, 0.005])
@pytest.mark.parametrize("three", [False, True])
def test_dominated_component_contributes_a_certified_zero(eps, three):
    # b is almost fully correlated with the far weaker a, so "b fails with a
    # safe" has no resolvable probability. The pairwise bound P(b) - P(a, b)
    # certifies the zero; the system is the one without b.
    from scipy.stats import multivariate_normal

    scale = np.sqrt(1 + eps**2)
    components = [
        ra.Component("a", lambda X: 2 - X),
        ra.Component("b", lambda X, Z: 5 - (X + eps * Z) / scale),
    ]
    exact = norm.sf(2)
    if three:
        components.insert(1, ra.Component("c", lambda X, Y: 2.5 - (X + Y) / np.sqrt(2)))
        joint = multivariate_normal.cdf(
            [-2, -2.5], cov=[[1, 1 / np.sqrt(2)], [1 / np.sqrt(2), 1]]
        )
        exact = norm.sf(2) + norm.sf(2.5) - joint
    result = ra.SystemFORM(model3(), ra.SeriesSystem(components)).run()
    assert result.status == "converged"
    assert result.failure_probability == pytest.approx(exact, rel=1e-6)
    assert result.correlation[0, -1] > 0.9997


def test_shared_subsystems_are_reduced_once():
    c = independent3()
    p = norm.sf(1)
    series = ra.SeriesSystem([c["a"], c["b"], c["c"]])
    exact = 1 - (1 - p) ** 3
    # The same subsystem 2**24 times over: its tree is never unfolded.
    shared = series
    for _ in range(24):
        shared = ra.ParallelSystem([shared, shared])
    result = ra.SystemFORM(model3(), shared).run()
    assert result.failure_probability == pytest.approx(exact, rel=1e-6)
    # At least three of five copies of one event is that event.
    analysis = ra.SystemFORM(model3(), ra.KOfNSystem([series] * 5, k=3))
    assert analysis._cut_sets == ((0,), (1,), (2,))
    assert analysis.run().failure_probability == pytest.approx(exact, rel=1e-6)


@pytest.mark.parametrize("kind", [ra.SeriesSystem, ra.ParallelSystem])
def test_near_opposing_pair_is_a_certified_zero(kind):
    # Both failing needs |Y| of order 8000: the pair integral underflows, and
    # the distance from the origin to the joint event certifies the zero.
    system = kind(
        [
            ra.Component("a", lambda X: 4 - X),
            ra.Component("b", lambda X, Y: 4 + (X + 1e-3 * Y) / np.sqrt(1 + 1e-6)),
        ]
    )
    result = ra.SystemFORM(model2(), system).run()
    exact = 2 * norm.sf(4) if kind is ra.SeriesSystem else 0
    assert result.failure_probability == pytest.approx(exact, rel=1e-9, abs=1e-300)
    assert result.intersections[0, 1] == 0


def test_zero_bound_is_valid_for_an_event_containing_the_origin():
    system = ra.SeriesSystem(
        [ra.Component("likely", lambda X: X - 1), ra.Component("rare", lambda Y: 1 - Y)]
    )
    analysis = ra.SystemFORM(model2(), system)
    analysis.run()
    likely, rare = norm.cdf(1), norm.sf(1)
    # The tail bound applies only when the origin is outside the event.
    assert analysis._tail_bound((0,), ()) == 1
    assert analysis._tail_bound((1,), ()) == pytest.approx(rare)
    assert analysis._cap((0,), ()) == pytest.approx(likely)
    assert analysis._cap((0,), (1,)) == pytest.approx(likely * (1 - rare))
    assert analysis._cap((0, 1), ()) == pytest.approx(likely * rare)


def test_cut_set_and_integral_limits(monkeypatch):
    many = [ra.Component(f"c{i}", lambda X: 3 - X) for i in range(30)]
    with pytest.raises(ValueError, match="minimal cut sets"):
        ra.SystemFORM(model2(), ra.KOfNSystem(many, k=15))
    components = {
        "a": ra.Component("a", lambda X: 2 - X),
        "b": ra.Component("b", lambda Y: 2 - Y),
        "c": ra.Component("c", lambda X, Y: 3 - (X + Y) / np.sqrt(2)),
        "d": ra.Component("d", lambda X, Y: 3 - (X - Y) / np.sqrt(2)),
    }
    system = ra.CutSetSystem(
        [["a", "b"], ["c", "d"], ["a", "c"]], components=components
    )
    analysis = ra.SystemFORM(model2(), system)
    result = analysis.run()
    # c and d together imply a, so "c and d fail with a safe" is empty: no
    # pair of components shows it. Given X > 2 the system fails when
    # Y > min(2, 3*sqrt(2) - X).
    from scipy.integrate import quad

    exact = quad(
        lambda x: norm.pdf(x) * norm.sf(min(2, 3 * np.sqrt(2) - x)), 2, 12, epsabs=0
    )[0]
    # Rank-deficient integrals: about 1e-4 at the default effort.
    assert result.failure_probability == pytest.approx(exact, rel=1e-3)
    assert analysis._n_integrals > 3
    monkeypatch.setattr("pystra.reliability.system_form._MAX_EVENTS", 3)
    with pytest.raises(RuntimeError, match="joint normal integrals"):
        analysis.run()
    assert not analysis._results_valid


@pytest.mark.parametrize(
    "probabilities,intersections",
    [
        ([0.1, 0.2], {}),
        ([0.1, 0.2], {(0, 1): 0.3}),
        ([float("nan")], {}),
        ([0.1, 0.2], {(0, 1): float("nan")}),
        ([0.8, 0.8], {(0, 1): 0.1}),
    ],
)
def test_invalid_bounds_inputs(probabilities, intersections):
    with pytest.raises(ValueError):
        ra.ditlevsen_bounds(probabilities, intersections)


def test_four_branch_against_nonlinear_reference():
    from scipy.integrate import quad

    s2 = np.sqrt(2)
    system = ra.SeriesSystem(
        [
            ra.Component("g1", lambda X, Y: 3 + 0.1 * (X - Y) ** 2 - (X + Y) / s2),
            ra.Component("g2", lambda X, Y: 3 + 0.1 * (X - Y) ** 2 + (X + Y) / s2),
            ra.Component("g3", lambda X, Y: X - Y + 6 / s2),
            ra.Component("g4", lambda X, Y: Y - X + 6 / s2),
        ]
    )
    analysis = ra.SystemFORM(model2(), system)
    analysis.run()
    # Tangent planes give |U1|>3 or |U2|>3 after an orthogonal rotation.
    p = norm.sf(3)
    assert analysis._Pf == pytest.approx(4 * p - 4 * p * p, rel=2e-4)
    reference = (
        2 * p + quad(lambda v: norm.pdf(v) * 2 * norm.sf(3 + 0.2 * v * v), -3, 3)[0]
    )
    rng = np.random.default_rng(2026)
    x, y = rng.standard_normal((2, 200000))
    estimate = system.failure_mask(X=x, Y=y).mean()
    se = np.sqrt(reference * (1 - reference) / len(x))
    assert abs(estimate - reference) < 5 * se
    # This nonlinear benchmark has genuine FORM model error.
    assert 1.1 < analysis._Pf / reference < 1.3


def test_original_cut_set_monte_carlo_shared_component():
    model = model3()
    components = {
        "a": ra.Component("a", lambda X: 1 - X),
        "b": ra.Component("b", lambda Y: 1 - Y),
        "c": ra.Component("c", lambda Z: 1 - Z),
    }
    system = ra.CutSetSystem([["a", "b"], ["a", "c"]], components=components)
    options = ra.SimulationOptions(n_samples=5000, target_cov=0)
    state = np.random.get_state()
    try:
        mc = ra.CrudeMonteCarlo(
            model=model,
            limit_state=system.as_limit_state(),
            options=options,
            rng=2026,
        )
        mc.run()
    finally:
        np.random.set_state(state)
    p = norm.sf(1)
    exact = 2 * p * p - p**3
    assert abs(mc._Pf - exact) < 5 * np.sqrt(exact * (1 - exact) / mc._k)
    assert mc._cov_q_bar[mc._k - 1] > 0


def test_nataf_factorisation_invariance_with_constants():
    results = []
    for factor in ["cholesky", "svd"]:
        options = ra.FORMOptions(transform=factor)
        model = model2(0.4)
        model.add_variable(ra.Constant("C", 2))
        system = ra.SeriesSystem(
            [
                ra.Component("a", lambda X, C: C - X),
                ra.Component("b", lambda X, Y: 3 - (X + Y)),
            ]
        )
        analysis = ra.SystemFORM(model, system, options=options)
        analysis.run()
        results.append(analysis)
    np.testing.assert_allclose(
        results[0]._correlation, results[1]._correlation, atol=1e-10
    )
    assert results[0]._Pf == pytest.approx(results[1]._Pf, rel=1e-7)


def test_unresolved_multivariate_zero_is_not_reported_as_safe(monkeypatch):
    model = model3()
    model.set_correlation([[1, 0.3, 0.3], [0.3, 1, 0.3], [0.3, 0.3, 1]])
    system = ra.ParallelSystem(
        [
            ra.Component("a", lambda X: 3 - X),
            ra.Component("b", lambda Y: 3 - Y),
            ra.Component("c", lambda Z: 3 - Z),
        ]
    )
    monkeypatch.setattr(
        "pystra.reliability.system_form.multivariate_normal.cdf", lambda *a, **kw: 0.0
    )
    analysis = ra.SystemFORM(model, system)
    with pytest.raises(RuntimeError, match="unresolved zero"):
        analysis.run()
    assert not analysis._results_valid


def test_single_rare_parallel_bounds_are_exact():
    result = ra.SystemFORM(
        model2(),
        ra.ParallelSystem([ra.Component("a", lambda X: 8 - X)]),
    )
    result.run()
    assert result._bounds == (result._Pf, result._Pf)


@pytest.mark.parametrize(
    "kind,exact", [(ra.SeriesSystem, 0.75), (ra.ParallelSystem, 0.25)]
)
def test_three_correlated_normal_orthant(kind, exact):
    model = model3()
    model.set_correlation([[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]])
    system = kind(
        [
            ra.Component("a", lambda X: -X),
            ra.Component("b", lambda Y: -Y),
            ra.Component("c", lambda Z: -Z),
        ]
    )
    result = ra.SystemFORM(model, system)
    result.run()
    # Trivariate zero-threshold orthant: 1/8 + sum(asin(rho_ij))/(4*pi).
    assert result._Pf == pytest.approx(exact, abs=2e-6)


def test_three_identical_directions():
    system = ra.ParallelSystem(
        [
            ra.Component("a", lambda X: 2 - X),
            ra.Component("b", lambda X: 3 - X),
            ra.Component("c", lambda X: 4 - X),
        ]
    )
    result = ra.SystemFORM(model2(), system)
    result.run()
    assert result._Pf == pytest.approx(norm.sf(4), rel=1e-8, abs=0)
