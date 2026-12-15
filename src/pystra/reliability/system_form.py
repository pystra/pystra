"""Component FORM approximation for series, parallel and cut-set failure events."""

import itertools
from typing import Literal

import numpy as np
from scipy.integrate import quad
from scipy.optimize import nnls
from scipy.stats import multivariate_normal, norm

import pystra as _pystra
from .analysis import AnalysisObject, _check_on_failure
from .form import FORM
from ..systems import (
    Component,
    System,
    SeriesSystem,
    ParallelSystem,
    KOfNSystem,
    CutSetSystem,
    TieSetSystem,
    ditlevsen_bounds,
)
from ..errors import AnalysisError
from ..options import FORMOptions
from ..results import SystemFORMResult

__all__ = ["SystemFORM"]

# Largest number of minimal cut sets, and of joint normal events integrated in
# one run, before the system is referred to original-system simulation.
_MAX_EVENTS = 4096


class _UnresolvedZero(AnalysisError):
    """A normal integral returned zero without proving the event empty."""


def _too_large(what="minimal cut sets"):
    raise ValueError(
        f"The system is too large for SystemFORM (limit: {_MAX_EVENTS} {what}); "
        "use original-system simulation"
    )


def _absorb(sets):
    """Drop duplicate sets and supersets, keeping first-seen order by size."""
    kept = []
    for candidate in sorted(dict.fromkeys(sets), key=len):
        if not any(other <= candidate for other in kept):
            kept.append(candidate)
            if len(kept) > _MAX_EVENTS:
                _too_large()
    return kept


def _minimal_cut_sets(system, index):
    """Return the minimal cut sets of *system* as frozensets of leaf indices.

    Only the topology classes of :mod:`pystra.systems` are recognized, by
    exact type: a subclass may combine its children differently. A subsystem
    that appears more than once is reduced once. The reduction stops with a
    ``ValueError`` once it has examined ``16 * _MAX_EVENTS`` candidate sets.
    """
    reduced = {}
    budget = 16 * _MAX_EVENTS

    def spend(candidates):
        nonlocal budget
        budget -= candidates
        if budget < 0:
            raise ValueError(
                "The system takes too much work to reduce to minimal cut sets; "
                "use original-system simulation"
            )

    def absorb(sets):
        sets = list(sets)
        spend(len(sets))
        return _absorb(sets)

    def both(first, second):
        # Both events occur: one cut set from each.
        spend(len(first) * len(second))
        return _absorb(a | b for a in first for b in second)

    def visit(node):
        if isinstance(node, Component):
            return [frozenset([index[id(node)]])]
        if id(node) in reduced:
            return reduced[id(node)]
        kind = type(node)
        if kind not in (
            SeriesSystem,
            ParallelSystem,
            KOfNSystem,
            CutSetSystem,
            TieSetSystem,
        ):
            raise TypeError(
                f"SystemFORM does not recognize the topology {kind.__name__}; "
                "use original-system simulation"
            )
        children = [visit(child) for child in node.children]
        if kind in (SeriesSystem, CutSetSystem):  # any child event
            sets = absorb(s for group in children for s in group)
        elif kind in (ParallelSystem, TieSetSystem):  # every child event
            sets = [frozenset()]
            for group in children:
                sets = both(sets, group)
        else:
            # at_least[j]: at least j of the children seen so far have failed.
            at_least = [[frozenset()]] + [[] for _ in range(node.k)]
            for group in children:
                for j in range(node.k, 0, -1):
                    at_least[j] = absorb([*at_least[j], *both(at_least[j - 1], group)])
            sets = at_least[node.k]
        reduced[id(node)] = sets
        return sets

    return visit(system)


def _disjoint_terms(failed, clauses):
    """Split "all of *failed* fail and every clause has a safe member".

    Yields ``(failed, safe)`` index tuples of mutually exclusive events whose
    union is that event. Each clause is split on its first safe member: the
    first is safe; or the first fails and the second is safe; and so on.
    """
    stack = [(tuple(failed), (), _absorb(frozenset(c) for c in clauses))]
    while stack:
        failed, safe, clauses = stack.pop()
        open_clauses = []
        for clause in clauses:
            if clause.intersection(safe):
                continue
            clause = clause.difference(failed)
            if not clause:
                break  # every member has failed: this branch is empty
            open_clauses.append(clause)
        else:
            if not open_clauses:
                yield failed, safe
                continue
            pivot = sorted(min(open_clauses, key=len))
            rest = [clause for clause in open_clauses if clause != frozenset(pivot)]
            for position, member in enumerate(pivot):
                stack.append((failed + tuple(pivot[:position]), safe + (member,), rest))


class SystemFORM(AnalysisObject):
    """Approximate a system failure event using component tangent planes.

    All components use the same complete stochastic model and transformation
    into independent normal coordinates, including the same Rosenblatt order.
    The topology is reduced to its minimal cut sets over the leaf components,
    so series, parallel, k-of-n, cut-set, tie-set and nested mixed systems
    built from the :mod:`pystra.systems` classes are all accepted. A system
    is rejected as too large if it has more than 4096 minimal cut sets, if
    reducing it to them examines more than 65536 candidate sets, or if it
    needs more than 4096 joint normal integrals: use original-system
    simulation.

    Parameters
    ----------
    model : StochasticModel
        Shared variables, constants and dependence model.
    system : System
        System failure event: a :class:`~pystra.systems.SeriesSystem`,
        :class:`~pystra.systems.ParallelSystem`,
        :class:`~pystra.systems.KOfNSystem`,
        :class:`~pystra.systems.CutSetSystem` or
        :class:`~pystra.systems.TieSetSystem`, possibly nested.
    options : FORMOptions, optional
        Component FORM settings. DDM gradients must use full model ordering.
    on_failure : {"raise", "return"}, default "raise"
        On a component's nonconvergence or a failed integration, raise :class:`~pystra.AnalysisError`, which carries
        the unconverged record in ``.result``, or return that record.
    maxpts : int, optional
        Maximum integration points per multivariate normal CDF call.
    abseps, releps : float, optional
        Requested absolute and relative integration tolerances. These are
        numerical targets, not certified error bounds or FORM model errors.

    Raises
    ------
    TypeError
        If *system* is not a system, or contains a ``System`` subclass defined
        outside :mod:`pystra.systems`, whose event logic is unknown.
    ValueError
        If component names repeat, or the system is too large: more than 4096
        minimal cut sets, more than 65536 candidate sets examined in reducing
        it to them, or more than 4096 joint normal integrals for its bounds.
        :meth:`run` raises :class:`~pystra.AnalysisError` if the probability
        itself needs more than 4096 integrals.

    Notes
    -----
    :meth:`run` returns a :class:`~pystra.results.SystemFORMResult` with each
    component's FORM record, the correlation of the linearized normal scores
    (neither the physical-variable nor the binary-failure correlation), the
    bounds on the linearized event and the pairwise intersections.

    The system probability is a sum over mutually exclusive events. The cut
    sets are taken in order of decreasing probability, and each contributes
    the event that it has fully failed while no earlier cut set has. That
    event is split into terms in which some components fail and others are
    safe, and each term is one multivariate normal integral. For a series
    system the terms are the first-failure events; a parallel system is a
    single term.

    An integral that returns exactly zero is accepted only when the event is
    bounded within the integration tolerance of the system probability. Two
    bounds are used: the univariate and pairwise probabilities of its
    components, and the normal tail beyond the distance from the origin to
    the event, which is zero for an empty event. They cover a component
    dominated by a weaker, almost fully correlated one, and combinations of
    failures that cannot occur together. Otherwise the analysis fails with
    an unresolved zero.

    Exact up to integration error for affine limit states in standard normal
    space. Nonlinear components remain first-order approximations, and FORM
    can find a local rather than global design point. Normal integration may
    vary between runs; tight tolerances do not certify rare-tail accuracy.
    """

    _options_type = FORMOptions
    _requires_limit_state = False

    def __init__(
        self,
        model: "_pystra.StochasticModel",
        system: System,
        *,
        options: "_pystra.FORMOptions | None" = None,
        on_failure: Literal["raise", "return"] = "raise",
        maxpts: int = 1000000,
        abseps: float = 1e-10,
        releps: float = 1e-5,
    ) -> None:
        if not isinstance(system, System):
            raise TypeError("SystemFORM requires a system of components")
        super().__init__(model, None, options)
        self.on_failure = _check_on_failure(on_failure)
        self.system = system
        leaves, seen = [], set()

        def collect(node):
            # Visit a shared subsystem once: its tree may unfold exponentially.
            if id(node) in seen:
                return
            seen.add(id(node))
            if isinstance(node, Component):
                leaves.append(node)
            else:
                for child in node.children:
                    collect(child)

        collect(system)
        if len({c.name for c in leaves}) != len(leaves):
            raise ValueError("SystemFORM requires unique component names")
        index = {id(component): i for i, component in enumerate(leaves)}
        cuts = _minimal_cut_sets(system, index)
        if len(cuts) > 1 and any(len(cut) > 1 for cut in cuts):
            # The bounds integrate every pair of cut sets with three or more
            # components between them: count those before any analysis runs.
            unions = set()
            for first, second in itertools.combinations(cuts, 2):
                if len(first | second) > 2:
                    unions.add(first | second)
                    if len(unions) > _MAX_EVENTS:
                        _too_large("joint normal integrals")
        self._cut_sets = tuple(tuple(sorted(cut)) for cut in cuts)
        if isinstance(maxpts, bool) or int(maxpts) != maxpts or maxpts < 1:
            raise ValueError("maxpts must be a positive integer")
        if not all(np.isfinite(t) and t > 0 for t in (abseps, releps)):
            raise ValueError("Integration tolerances must be positive and finite")
        self.components = tuple(leaves)
        self.maxpts, self.abseps, self.releps = int(maxpts), abseps, releps
        self._clear_results()

    def _clear_results(self):
        self._results_valid = False
        self._component_results = {}
        self._Pf = self._beta = self._bounds = None
        self._betas = self._alphas = self._correlation = None
        self._probabilities = self._intersections = None
        self._events = {}
        self._n_integrals = 0
        self._unresolved = 0.0

    def _event(self, failed, safe=()):
        """Probability that every *failed* score fails and every *safe* one is safe.

        Results are cached. An unresolved zero counts as zero, and a rigorous
        upper bound on the event is added to ``self._unresolved``.
        """
        key = (frozenset(failed), frozenset(safe))
        if key in self._events:
            return self._events[key]
        if not safe and len(failed) == 1:
            value = float(self._probabilities[failed[0]])
        elif not safe and len(failed) == 2:
            value = float(self._intersections[failed[0], failed[1]])
        else:
            self._n_integrals += 1
            if self._n_integrals > _MAX_EVENTS:
                raise AnalysisError(
                    f"The system needs more than {_MAX_EVENTS} joint normal "
                    "integrals; use original-system simulation"
                )
            ids = [*safe, *failed]
            signs = np.array([1.0] * len(safe) + [-1.0] * len(failed))
            covariance = self._correlation[np.ix_(ids, ids)] * np.outer(signs, signs)
            try:
                value = self._cdf(self._betas[ids] * signs, covariance)
            except _UnresolvedZero:
                value = 0.0
                self._unresolved += self._cap(failed, safe)
        self._events[key] = value
        return value

    def _cap(self, failed, safe):
        """Upper bound on an event that needs no multivariate integration.

        The smaller of the tail bound and the bounds given by the univariate
        and pairwise probabilities of the event's components.
        """
        p, joint = self._probabilities, self._intersections
        caps = [self._tail_bound(failed, safe)]
        caps += [p[i] for i in failed]
        caps += [1 - p[i] for i in safe]
        caps += [joint[i, j] for i, j in itertools.combinations(failed, 2)]
        caps += [p[i] - joint[i, j] for i in failed for j in safe]
        caps += [
            1 - p[i] - p[j] + joint[i, j] for i, j in itertools.combinations(safe, 2)
        ]
        return float(max(min(caps), 0.0))

    def _tail_bound(self, failed, safe):
        """Normal tail beyond the distance from the origin to an event.

        The event is an intersection of half-spaces in standard normal space.
        If the origin is outside it, the event lies in the half-space tangent
        at its nearest point. An empty intersection has probability zero. An
        event that contains the origin is not bounded this way.
        """
        # Nearest point of {u: G u >= h} by Lawson and Hanson's reduction of
        # least-distance programming to non-negative least squares.
        ids = [*failed, *safe]
        signs = np.array([-1.0] * len(failed) + [1.0] * len(safe))
        constraints = np.vstack(
            [(self._alphas[ids] * signs[:, None]).T, -signs * self._betas[ids]]
        )
        target = np.zeros(constraints.shape[0])
        target[-1] = 1.0
        try:
            multipliers, _ = nnls(constraints, target)
        except RuntimeError:
            return 1.0
        residual = constraints @ multipliers - target
        if residual[-1] > -1e-12:
            return 0.0  # the half-spaces have no common point
        distance = np.linalg.norm(residual[:-1]) / -residual[-1]
        return float(norm.sf(distance)) if distance > 1e-8 else 1.0

    def _cdf(self, upper, correlation):
        for i in range(len(upper)):
            for j in range(i):
                if correlation[i, j] == -1 and upper[i] + upper[j] <= 0:
                    return 0.0  # Proven empty event (up to a zero-mass boundary).
        if len(upper) == 1:
            return float(norm.cdf(upper[0]))
        if np.array_equal(correlation, np.eye(len(upper))):
            return float(np.prod(norm.cdf(upper)))
        if np.all(np.abs(correlation[0]) == 1):
            # Every score is the same normal variable, possibly negated.
            positive = correlation[0] == 1
            hi = float(np.min(upper[positive]))
            lo = float(np.max(-upper[~positive])) if np.any(~positive) else -np.inf
            if hi <= lo:
                return 0.0
            if lo > 0:
                return float(norm.sf(lo) - norm.sf(hi))
            return float(norm.cdf(hi) - norm.cdf(lo))
        # Split independent score groups before integration. This also avoids
        # unstable high-dimensional singular CDFs for opposing pairs along
        # independent directions (e.g. the four-branch benchmark).
        remaining = set(range(len(upper)))
        groups = []
        while remaining:
            group = {remaining.pop()}
            frontier = list(group)
            while frontier:
                i = frontier.pop()
                neighbours = {
                    j
                    for j in remaining
                    if abs(correlation[i, j]) > 8 * np.finfo(float).eps
                }
                remaining.difference_update(neighbours)
                group.update(neighbours)
                frontier.extend(neighbours)
            groups.append(sorted(group))
        if len(groups) > 1:
            return float(
                np.prod(
                    [
                        self._cdf(upper[ids], correlation[np.ix_(ids, ids)])
                        for ids in groups
                    ]
                )
            )
        # Exact degeneracies avoid unstable bivariate integration at rho=+/-1.
        if len(upper) == 2:
            rho = correlation[0, 1]
            if rho == 1.0:
                return float(norm.cdf(min(upper)))
            if rho == -1.0:
                lo, hi = -upper[1], upper[0]
                if hi <= lo:
                    return 0.0
                if lo > 0:
                    return float(norm.sf(lo) - norm.sf(hi))
                return float(norm.cdf(hi) - norm.cdf(lo))
            # Integrate the conditional normal directly. Relative tolerance
            # matters here: default absolute CDF tolerances can return zero
            # for representable rare joint probabilities.
            a, b = sorted(upper)
            sigma = np.sqrt((1 - rho) * (1 + rho))
            value, error = quad(
                lambda x: norm.pdf(x) * norm.cdf((b - rho * x) / sigma),
                -np.inf,
                a,
                epsabs=0,
                epsrel=max(self.releps, 1e-12),
                limit=200,
            )
            if error > max(self.abseps / len(self.components), self.releps * value):
                raise AnalysisError(
                    "Bivariate normal integration did not meet tolerance"
                )
            if value == 0:
                raise _UnresolvedZero(
                    "Bivariate probability underflow or unresolved rare tail"
                )
            return float(value)
        value = float(
            multivariate_normal.cdf(
                upper,
                cov=correlation,
                allow_singular=True,
                maxpts=self.maxpts,
                abseps=self.abseps / len(self.components),
                releps=self.releps,
            )
        )
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise AnalysisError("Normal probability integration failed")
        if value == 0:
            raise _UnresolvedZero(
                "Normal integration returned an unresolved zero probability"
            )
        return value

    def run(self) -> "_pystra.SystemFORMResult":
        """Run each unique component once, then integrate the system event.

        Returns a :class:`SystemFORMResult`.
        """
        records = {}
        try:
            return self._run(records)
        except AnalysisError as error:
            result = SystemFORMResult(
                method="SystemFORM",
                status="not_converged",
                message=str(error),
                n_limit_state_evaluations=sum(
                    record.n_limit_state_evaluations for record in records.values()
                ),
                variable_names=tuple(self.model.get_variables()),
                failure_probability=None,
                beta=None,
                bounds=None,
                component_results=records,
                correlation=None,
                intersections=None,
                options=self.options,
            )
            if self.on_failure == "raise":
                raise AnalysisError(str(error), result) from error
            return result

    def _run(self, records):
        """Run the components into *records*, then integrate the system event."""
        self._clear_results()
        for component in self.components:
            form = FORM(
                self.model,
                component.as_limit_state(),
                options=self.options,
                on_failure="return",
            )
            self._component_results[component.name] = form
            try:
                records[component.name] = form.run()
                if form.transform.standard_space != "normal":
                    raise ValueError(
                        "SystemFORM requires independent normal space; select Rosenblatt"
                    )
            except (ValueError, FloatingPointError) as error:
                raise AnalysisError(
                    f"Component '{component.name}' FORM failed: {error}"
                ) from error
            if not form._converged or not np.isfinite(form._beta):
                raise AnalysisError(
                    f"Component '{component.name}' FORM did not converge"
                )

        self._betas = np.array([f._beta for f in self._component_results.values()])
        self._alphas = np.array([f._alpha[0] for f in self._component_results.values()])
        self._correlation = np.clip(self._alphas @ self._alphas.T, -1, 1)
        np.fill_diagonal(self._correlation, 1.0)
        # Recognize identical/opposing vectors at floating-point precision;
        # their dot product can otherwise be one ulp short of +/-1.
        for i, alpha in enumerate(self._alphas):
            for j in range(i):
                for sign in (-1, 1):
                    if np.allclose(
                        alpha,
                        sign * self._alphas[j],
                        rtol=0,
                        atol=8 * np.finfo(float).eps,
                    ):
                        self._correlation[i, j] = self._correlation[j, i] = sign
        self._probabilities = norm.sf(self._betas)
        n = len(self.components)
        pairwise = np.diag(self._probabilities)
        for i in range(n):
            for j in range(i):
                ids = [i, j]
                try:
                    value = self._cdf(
                        -self._betas[ids], self._correlation[np.ix_(ids, ids)]
                    )
                except _UnresolvedZero:
                    value = 0.0
                    self._unresolved += min(
                        self._probabilities[i],
                        self._probabilities[j],
                        self._tail_bound(ids, ()),
                    )
                lo = max(0.0, self._probabilities[i] + self._probabilities[j] - 1)
                hi = min(self._probabilities[i], self._probabilities[j])
                if value < lo - self.abseps or value > hi + self.abseps:
                    raise AnalysisError("Pair probability violates marginal bounds")
                pairwise[i, j] = pairwise[j, i] = np.clip(value, lo, hi)
        self._intersections = pairwise

        cuts = self._cut_sets
        # Tolerance of the final check of the sum against the bounds.
        check = self.releps
        if len(cuts) == 1:
            # One cut set: every member fails. Marginal (Frechet) bounds.
            members = self._probabilities[list(cuts[0])]
            self._bounds = (
                float(
                    members[0]
                    if len(members) == 1
                    else max(0, members.sum() - len(members) + 1)
                ),
                float(members.min()),
            )
            pf = self._event(cuts[0])
        else:
            # Ditlevsen bounds on the union of the cut-set events.
            if any(len(cut) > 1 for cut in cuts):
                # These bounds are themselves integrated. Rank-deficient
                # normal integrals reach about 1e-4 at the default effort,
                # whatever tolerance is requested.
                check = max(check, 1e-3)
            p_cut = np.array([self._event(cut) for cut in cuts])
            p_pair = np.diag(p_cut)
            for i in range(len(cuts)):
                for j in range(i):
                    value = self._event(tuple(sorted({*cuts[i], *cuts[j]})))
                    lo = max(0.0, p_cut[i] + p_cut[j] - 1)
                    hi = min(p_cut[i], p_cut[j])
                    p_pair[i, j] = p_pair[j, i] = np.clip(value, lo, hi)
            order = np.argsort(-p_cut)
            self._bounds = ditlevsen_bounds(p_cut, p_pair, ordering=order)
            # Disjoint events: cut set fully failed, no earlier cut set has.
            # For a series system this is "component i fails first"; it
            # avoids catastrophic cancellation in 1 - P(all safe).
            pf = 0.0
            for position, current in enumerate(order):
                clauses = [
                    set(cuts[earlier]).difference(cuts[current])
                    for earlier in order[:position]
                ]
                for failed, safe in _disjoint_terms(cuts[current], clauses):
                    pf += self._event(failed, safe)
        lo, hi = self._bounds
        tolerance = self.abseps + self.releps * max(lo, abs(pf))
        if self._unresolved > tolerance:
            raise AnalysisError(
                "Normal integration returned an unresolved zero probability"
            )
        tolerance = self.abseps + check * max(lo, abs(pf))
        if not np.isfinite(pf) or pf < lo - tolerance or pf > hi + tolerance:
            raise AnalysisError(
                "System integration is inconsistent with probability bounds"
            )
        if pf == 0 and lo > 0:
            raise AnalysisError(
                "System probability underflow; increase integration accuracy"
            )
        self._Pf = float(np.clip(pf, 0, 1))
        self._beta = float(-norm.ppf(self._Pf))
        self._results_valid = True
        return SystemFORMResult(
            method="SystemFORM",
            status="converged",
            message="Every component FORM analysis converged",
            n_limit_state_evaluations=sum(
                record.n_limit_state_evaluations for record in records.values()
            ),
            variable_names=tuple(self.model.get_variables()),
            failure_probability=self._Pf,
            beta=self._beta,
            bounds=tuple(float(bound) for bound in self._bounds),
            component_results=records,
            correlation=self._correlation,
            intersections=self._intersections,
            options=self.options,
        )
