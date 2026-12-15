.. _chap_system:

System reliability
==================

PySTRA separates the system failure event from its probability calculation.
The ``pystra.systems`` topology classes compose component limit states for
simulation. ``SystemFORM`` estimates the probability of any of these
topologies from separate component FORM analyses in one shared standard normal
space.

Do not use ordinary FORM or SORM on the combined min/max function as a general
system reliability method. One tangent plane can miss other failure regions,
and ties can give misleading or zero finite-difference gradients.

The sign convention is the usual PySTRA convention: positive values are safe
and negative values indicate failure.

Series and parallel systems
---------------------------

A series system fails when any child component or subsystem fails.  Its
equivalent limit-state value is therefore

.. math::

   g_\mathrm{series}(x) = \min_i g_i(x).

A parallel system fails only when all child components or subsystems fail.  Its
equivalent limit-state value is therefore

.. math::

   g_\mathrm{parallel}(x) = \max_i g_i(x).

Systems can be nested, so a user can describe a known structural topology
without enumerating every failure path manually.  This includes common branch
system benchmarks such as the :ref:`four-branch series example
<ref-schueremans-2005>`.

Original-system Monte Carlo
---------------------------

.. code-block:: python

   import pystra as ra

   system = ra.SeriesSystem(
       [
           ra.Component("flexure", lambda R, S: R - S),
           ra.Component("shear", lambda V, S: V - 2.0 * S),
           ra.ParallelSystem(
               [
                   ra.Component("backup_a", lambda A: A),
                   ra.Component("backup_b", lambda B: B),
               ]
           ),
       ],
       name="frame",
   )

   limit_state = system.as_limit_state()

   model = ra.StochasticModel()
   model.add_variable(ra.Normal("R", 10.0, 1.0))
   model.add_variable(ra.Normal("V", 12.0, 1.0))
   model.add_variable(ra.Normal("S", 4.0, 1.0))
   model.add_variable(ra.Normal("A", 1.0, 0.5))
   model.add_variable(ra.Normal("B", 1.0, 0.5))

   import numpy as np

   # 100 000 samples is the maximum budget; the run may stop at the target CoV
   options = ra.SimulationOptions(n_samples=100_000)
   result = ra.CrudeMonteCarlo(model, limit_state, options=options, rng=2026).run()
   print(result.failure_probability, result.coefficient_of_variation, result.n_samples)

Monte Carlo evaluates the original nonlinear failure event, including mixed
and cut/tie-set topologies. The reported CoV describes sampling uncertainty.
Zero observed failures do not establish a zero failure probability: increase
the sample budget or use a validated rare-event method. The legacy Monte Carlo
beta value is not meaningful when no failures are observed.

Component functions may use only the stochastic variables they need.  Extra
model variables are filtered at the component boundary, which keeps small
component functions reusable inside larger systems.

Component-based system FORM
---------------------------

.. code-block:: python

   from scipy.stats import norm

   model = ra.StochasticModel()
   model.add_variable(ra.Normal("X", 0.0, 1.0))
   model.add_variable(ra.Normal("Y", 0.0, 1.0))
   components = [
       ra.Component("a", lambda X: 3.0 - X),
       ra.Component("b", lambda Y: 3.0 - Y),
   ]
   analysis = ra.SystemFORM(model, ra.SeriesSystem(components))
   analysis_result = analysis.run()
   print(analysis_result.failure_probability)  # approximately 0.002697974
   print(analysis_result.beta)     # equivalent system index
   print(analysis_result.bounds)        # Ditlevsen bounds on the linearized event
   print(analysis_result.correlation)   # correlations of normal scores
   print(analysis_result.component_results["a"].design_point_u)

   p = norm.sf(3.0)
   assert abs(analysis_result.failure_probability - (2*p - p*p)) < 1e-10

Use ``ParallelSystem(components)`` for joint failure; the exact result in this
example is ``p*p``. Shared component objects are analyzed once, and component
names must be unique.

Nested, k-of-n, cut-set and tie-set systems are accepted as well: the topology
is reduced to its minimal cut sets over the components. Two kinds of input
are rejected, and need original-system simulation. One is a system that is too
large: it has more than 4096 minimal cut sets, reducing it to them examines
more than 65536 candidate sets, or its evaluation needs more than 4096 joint
normal integrals. The other is a user-defined ``System`` subclass, whose event
logic ``SystemFORM`` cannot know.

For each component, FORM finds a tangent failure half-space in the same
independent standard normal coordinates:

.. math::

   F_i \approx \{\alpha_i^T U > \beta_i\},
   \qquad R_{ij}=\alpha_i^T\alpha_j.

This includes dependence caused by shared variables and the input copula.
``correlation`` is the correlation of the linearized normal
scores, not of the physical variables or binary failure indicators. All
components retain the full model variable order. DDM functions must return
gradients in that full order, including zeros for unused variables.

The record's ``component_results`` holds each component's ``FORMResult``,
including its convergence status and residuals. A failed component analysis
raises ``AnalysisError``, or with ``on_failure="return"`` gives a record without
a system probability. Ordinary ``FORM`` likewise raises when it exhausts its
iterations, or warns and returns its unconverged record.

The system probability is a sum over mutually exclusive events. The cut sets
are taken in order of decreasing probability. Each contributes the event that
it has fully failed while no earlier cut set has, split into terms in which
some components fail and others are safe. Each term is one multivariate normal
integral. For a series system the terms are the first-failure events, which
avoids subtracting an almost-unit survival probability. A parallel system is a
single joint failure event. :doc:`theory/systems` gives the decomposition.

Singular component correlation matrices are supported, but integrate less
accurately. With more components than random variables, expect a relative
accuracy of about ``1e-4`` at the default ``maxpts``, whatever ``releps``
requests. ``maxpts``, ``abseps`` and ``releps`` control integration effort and
requested tolerances; they do not certify numerical accuracy in rare
multivariate tails. Bivariate integration uses relative-tolerance quadrature.
Check sensitivity to tighter tolerances for demanding problems.

An integral can return exactly zero for an event that is empty or too rare to
resolve. A component failing while a weaker, almost fully correlated one stays
safe is such an event; so is the joint failure of two almost opposed
components. The zero is accepted when the event is bounded within
the integration tolerance of the system probability, by the pairwise
probabilities of its components or by the normal tail beyond its distance from
the origin. Otherwise the analysis fails with an unresolved zero; loosen
``releps`` or use original-system simulation. This is most likely with more
components than random variables, where rare events bounded by several
failure planes are often not resolved. Because the integration is randomized,
such a system can fail in one run and pass in the next.

Series results include Ditlevsen bounds from the component and pairwise
probabilities. A single cut set, such as a parallel system, has the
marginal/Frechet bounds. Other topologies have Ditlevsen bounds on the union
of the cut-set events, from integrated cut-set probabilities and their pairwise
intersections. Those bounds carry integration error, and the analysis fails
only if the probability lies outside them by more than ``1e-3`` in relative
terms. Every result includes ``intersections``, the pairwise component
probabilities.

All of these bounds apply to the linearized events, with numerically
evaluated probabilities. They are not guaranteed
bounds on the original nonlinear system. Component FORM may also find a local
design point; convergence alone does not establish global accuracy. The optional
:ref:`Strong Maximum Test <chap_strong_maximum>` can check each component
for competing regions on an enlarged sphere.

The method is exact up to integration error for affine limit states in
standard normal space. For nonlinear components, compare with original-system
simulation. The four-branch notebook illustrates the difference between the
first-order approximation and the nonlinear event probability.

Event topologies
----------------

Structural systems are often specified as event logic once the engineer has
identified the relevant component limit states.  PySTRA provides three small
helpers for that layer:

``KOfNSystem``
   fails when at least ``k`` children fail.  ``KOfNSystem(children, k=1)`` has
   the same failure event as a series system, and ``KOfNSystem(children, k=n)``
   has the same failure event as a parallel system.

``CutSetSystem``
   fails when any supplied cut set has fully failed.  This is useful when the
   user already knows the minimal cut sets of the structure.

``TieSetSystem``
   remains safe when any supplied tie set remains fully safe.  This is useful
   for path-based descriptions of redundant systems.

For example, :ref:`Song and Der Kiureghian's rigid-plastic cantilever-bar
benchmark <ref-song-2003>`
has the system failure event

.. math::

   E_\mathrm{sys} = E_1 E_2 \cup E_3 E_4 \cup E_3 E_5.

This can be represented directly from named components:

.. code-block:: python

   components = {
       "E1": ra.Component("E1", lambda T, X: T - 5.0 * X / 16.0),
       "E2": ra.Component("E2", lambda M, L, X: M - L * X),
       "E3": ra.Component("E3", lambda M, L, X: M - 3.0 * L * X / 8.0),
       "E4": ra.Component("E4", lambda M, L, X: M - L * X / 3.0),
       "E5": ra.Component("E5", lambda M, L, T, X: M + 2.0 * L * T - L * X),
   }

   system = ra.CutSetSystem(
       [["E1", "E2"], ["E3", "E4"], ["E3", "E5"]],
       components=components,
   )

``SystemFORM`` accepts this system as it stands. With the paper's independent
normal variables the limit states are affine, so the result is exact up to
integration error:

.. code-block:: python

   model = ra.StochasticModel()
   model.add_variable(ra.Normal("M", 1000.0, 300.0))
   model.add_variable(ra.Normal("T", 110.0, 20.0))
   model.add_variable(ra.Normal("X", 150.0, 30.0))
   model.add_variable(ra.Constant("L", 5.0))

   result = ra.SystemFORM(model, system).run()
   print(result.failure_probability)  # approximately 7.7486e-3

The paper's linear-programming bounds from component and pairwise
probabilities are ``7.74855152e-3`` to ``7.74855155e-3``. The result agrees
with them to six significant figures, and ``result.intersections`` reproduces
the paper's Table 5 of component and pairwise probabilities. The means and
standard deviations above are the assignment that reproduces that table. The
paper's text prints the same six numbers against different symbols, which
gives different component probabilities.

Cut sets also describe failure that needs several neighbouring members, such
as a deck that fails when any three adjacent girders of five have failed:

.. code-block:: python

   girders = [ra.Component(f"girder{i + 1}", margin(i)) for i in range(5)]
   deck = ra.CutSetSystem([girders[i : i + 3] for i in range(3)])
   result = ra.SystemFORM(model, deck).run()

Here ``margin(i)`` returns the limit-state function of girder ``i``.

These topologies preserve the failure sign for direct Monte Carlo and Boolean
enumeration. The current k-of-n performance function is a discrete count;
its plateaus make it unsuitable as a general subset-simulation performance
measure. Existing line sampling assumes one failure tail per line, and existing
importance sampling uses one FORM design point. Neither should be assumed to
cover arbitrary system failure regions. ``SystemFORM`` is not affected: it
works from the component limit states and the minimal cut sets, not from the
system performance function.

Ditlevsen bounds
----------------

When component event probabilities and pairwise intersection probabilities are
available, :func:`pystra.ditlevsen_bounds` computes :ref:`Ditlevsen's
second-order bounds <ref-ditlevsen-1979>` for a union of failure
events.  The event ordering can be supplied explicitly, or exhaustively
optimized for small systems. Every pair must be supplied (explicit zero for
disjoint events); nonfinite values and violations of marginal/Frechet bounds
are rejected. These checks do not prove global consistency of all supplied
probabilities.

.. code-block:: python

   probabilities = [0.1, 0.2]
   intersections = {(0, 1): 0.03}

   lower, upper = ra.ditlevsen_bounds(probabilities, intersections)

For two events the bounds collapse to the exact inclusion-exclusion result.
For larger systems they provide a cheap check on simulation estimates and a
useful validation target for future system FORM approximations.  The initial
test suite includes :ref:`Mainçon's identical 100-element series benchmark
<ref-maincon-2000>`, where the Ditlevsen
upper bound is approximately ``6.216e-2``.

Scope and transformations
-------------------------

The system module composes limit-state functions in the original physical
variables.  The isoprobabilistic transformation to standard space remains the
responsibility of the selected PySTRA analysis method and its options
(``FORMOptions`` or ``SimulationOptions``).  This keeps system topology separate from the probability
transformation, following the same conceptual split used in structural
reliability methods generally.

``SystemFORM`` requires independent normal coordinates, with the same
transformation and conditioning order for every component. Gaussian Nataf
and :ref:`Rosenblatt transformations <chap_copulas>` are supported. For a
Student-t copula, use Rosenblatt; spherical Student-t Nataf space is rejected.

The :doc:`Rosenblatt ordering tutorial <notebooks/ex_rosenblatt_system_order>`
reproduces Meinen and Steenbergen's (2025) system example. It shows why a
shared transformation matters, why a non-Gaussian copula can retain order
sensitivity in FORM, and how original-event calculations check the approximation.
Automatic failure-path enumeration,
load redistribution and importance sampling around multiple design points
remain future extensions.

Validation benchmarks
---------------------

The current validation suite checks exact Boolean behavior for series,
parallel, k-of-n, cut-set, and tie-set systems; integration with PySTRA's
``LimitState`` evaluation; independent and correlated linear system
probabilities; identical and opposing component directions; positive rescaling;
shared components; failed FORM diagnostics; and Ditlevsen input validation.
For ``SystemFORM`` it also checks cut-set, tie-set, k-of-n and mixed systems
against exact results for independent components; :ref:`Song and Der
Kiureghian's cantilever-bar cut-set system <ref-song-2003>` against the
paper's bounds and pairwise probabilities; a three-adjacent-of-five
cut-set system against a conditional-independence integral; a component
dominated by an almost identical weaker one; two almost opposed components;
a combination of failures that cannot occur together; and subsystems shared
many times over. Against published results, it checks :ref:`Ditlevsen's
portal frame <ref-ditlevsen-1979>` against his bounds, :ref:`Ang and Tang's
three-wire brittle bundle <ref-ang-tang-1984>` [AngTang1984]_, written as six
cut sets, against their integrated probability, and series, parallel and
nested systems from Kang and Song (2010), Ditlevsen (1984), Zhang (1993),
Zhao, Zhong and Ang (2007) and Thoft-Christensen and Murotsu (1986) against
their exact, simulated or bounded values. ``tests/test_system_form_literature.py``
gives the full citation, page and published value for each.
The legacy combined-limit-state FORM smoke test checks execution only, not
system probability accuracy.

The next benchmarks to add before extending the approximation methods are:

- :ref:`Song and Der Kiureghian's linear-programming bounds
  <ref-song-2003>` for general systems;
- :ref:`Daniels equal-load-sharing bundle examples <ref-daniels-1945>`
  [Daniels1945]_ with more wires or ductile behaviour;
- :ref:`Mainçon's correlated series-system cases <ref-maincon-2000>` and
  related equivalent planes comparisons.

**Continue:** :doc:`notebooks/ex_system_reliability` · :doc:`api/reliability` · :doc:`theory/systems`
