System reliability
==================

.. _id1:


System reliability concerns a structure whose failure is governed by more than
one component event.  If the component limit states are
:math:`g_i(\mathbf{X})`, the component failure events are

.. math::

   F_i = \{g_i(\mathbf{X}) \leq 0\}.

For a series system the system failure event is the union of component failure
events,

.. math::

   F_\mathrm{series} = \bigcup_{i=1}^{n} F_i,

and the equivalent scalar limit-state function can be written as

.. math::

   g_\mathrm{series}(\mathbf{X}) = \min_i g_i(\mathbf{X}).

For a parallel system the system failure event is the intersection of component
failure events,

.. math::

   F_\mathrm{parallel} = \bigcap_{i=1}^{n} F_i,

with equivalent scalar limit-state function

.. math::

   g_\mathrm{parallel}(\mathbf{X}) = \max_i g_i(\mathbf{X}).

These min/max forms are useful because they preserve the standard PySTRA sign
convention: positive means safe and non-positive means failed.  They also
allow the same system definition to be passed to simulation methods, active
learning, and, when the envelope is sufficiently smooth near the controlling
point, FORM/SORM.

k-of-n, cut-set, and tie-set systems
------------------------------------

More general topologies are often described in terms of events rather than a
single analytic limit-state expression [Ditlevsen2007]_.  A k-of-n system
fails when at least :math:`k` component events have occurred:

.. math::

   F_{k|n} =
   \left\{\sum_{i=1}^{n} I(F_i) \geq k\right\},

where :math:`I(F_i)` is one if event :math:`F_i` occurs and zero otherwise.
This representation is exact for Boolean enumeration and simulation, but it is
not generally differentiable.

If the minimum cut sets :math:`C_m` are known, the system failure event can be
written as

.. math::

   F_\mathrm{sys} =
   \bigcup_{m=1}^{n_c} \left(\bigcap_{i \in C_m} F_i\right).

The dual path, or tie-set, representation writes the safe event as the union
of working tie sets.  For tie sets :math:`T_m`,

.. math::

   S_\mathrm{sys} =
   \bigcup_{m=1}^{n_t} \left(\bigcap_{i \in T_m} \bar{F}_i\right).

Cut-set and tie-set descriptions are common in structural system reliability
because they let the engineer encode known collapse mechanisms or load paths
without enumerating every possible Boolean state [Song2003]_.

Ditlevsen bounds
----------------

For a series system, exact evaluation of
:math:`P(\cup_i F_i)` may require high-dimensional integration over a union of
failure domains.  If the component probabilities :math:`P(F_i)` and pairwise
intersections :math:`P(F_i \cap F_j)` are available, Ditlevsen's bounds give a
second-order estimate of the union probability [Ditlevsen1979]_.  For a chosen
event ordering, the lower bound is

.. math::

   P_L =
   P(F_1) +
   \sum_{i=2}^{n}
   \max\left[
      P(F_i) - \sum_{j=1}^{i-1} P(F_i \cap F_j),\ 0
   \right],

and the upper bound is

.. math::

   P_U =
   \sum_{i=1}^{n} P(F_i)
   - \sum_{i=2}^{n} \max_{1 \leq j < i} P(F_i \cap F_j).

The bounds depend on event ordering.  For small systems the ordering can be
checked exhaustively; for large systems, the ordering should be chosen using
engineering judgement or a heuristic.  Mainçon's 100-element series-system
benchmark is a useful validation case because it reports component and
pairwise probabilities directly [Maincon2000]_.

Linear-programming bounds generalize this idea to arbitrary systems and
arbitrary available event information.  Song and Der Kiureghian showed that LP
bounds can use component, pairwise, and higher-order event probabilities for
general cut-set systems, including the rigid-plastic cantilever-bar benchmark
[Song2003]_.  This is a natural extension beyond the current Ditlevsen bounds
API.

Four-branch case
----------------

The four-branch case is a widely used benchmark for reliability algorithms
because it has multiple disconnected failure regions [Schueremans2005]_.  With
independent standard normal variables :math:`X_1` and :math:`X_2`, it is
defined by

.. math::

   g_\mathrm{FBC}(\mathbf{X}) = \min(g_1, g_2, g_3, g_4),

where

.. math::

   \begin{aligned}
   g_1 &= 3 + 0.1(X_1 - X_2)^2 - \frac{X_1 + X_2}{\sqrt{2}}, \\
   g_2 &= 3 + 0.1(X_1 - X_2)^2 + \frac{X_1 + X_2}{\sqrt{2}}, \\
   g_3 &= (X_1 - X_2) + \frac{6}{\sqrt{2}}, \\
   g_4 &= (X_2 - X_1) + \frac{6}{\sqrt{2}}.
   \end{aligned}

The benchmark is a series system in event terms, but a single FORM analysis
can find only one local design point.  Simulation, subset simulation, and
active-learning methods are therefore better suited to estimating the global
failure probability unless a dedicated first-order system reliability method,
such as ``SystemFORM`` below, is used.

First-order system reliability
------------------------------

First-order system reliability methods approximate each component failure
surface near its design point and then integrate the resulting system event in
standard normal space.  This requires more information than a scalar topology:
component design points, component normal vectors, dependence between
linearized events, and a clear isoprobabilistic transformation.  Rosenblatt
transformations add an additional ordering issue because the transformed
standard-space geometry can depend on the conditioning order [Meinen2025]_.

For this reason PySTRA separates four tasks:

1. users encode the system topology using series, parallel, k-of-n, cut-set,
   or tie-set systems;
2. ``SystemFORM`` approximates the probability of that topology from one FORM
   analysis per component, all in the same standard normal space;
3. simulation and active-learning methods estimate the probability of the
   original event directly, and check the first-order result;
4. analytical bounds such as Ditlevsen bounds are computed from event
   probabilities when those probabilities are available.

In ``SystemFORM``, each component :math:`i` contributes
a tangent half-space with index :math:`\beta_i` and unit normal
:math:`\alpha_i`, so the linearized component events are thresholds on
correlated standard normal scores with :math:`R_{ij} = \alpha_i^T \alpha_j`.
The topology is reduced to minimal cut sets :math:`C_1, \dots, C_{n_c}`, with
:math:`E_m = \bigcap_{i \in C_m} F_i`. Ordering the cut sets by decreasing
probability, the union is a sum of mutually exclusive events:

.. math::

   P(F_\mathrm{sys}) =
   \sum_{m=1}^{n_c} P\left(E_m \cap \bigcap_{l < m} \bar{E}_l\right).

Given :math:`E_m`, cut set :math:`l` has not failed when at least one member
of :math:`C_l \setminus C_m` is safe. Splitting on the first safe member
(the first is safe; or the first fails and the second is safe; and so on)
expands each term into events that fix some components as failed and others
as safe. Each is an orthant probability of the scores, which is one
multivariate normal integral. For singleton cut sets this is the first-failure
decomposition of a series system, and a single cut set is one joint failure
probability.

Such an event is an intersection of half-spaces in standard normal space, so
it is convex. If its nearest point to the origin is at distance
:math:`\delta`, the event lies in the half-space tangent at that point and

.. math::

   P\left(\bigcap_i H_i\right) \leq \Phi(-\delta),

with probability zero if the half-spaces have no common point. The nearest
point is a least-distance problem, solved as a non-negative least-squares
problem [Lawson1995]_. ``SystemFORM`` uses this bound, and the bound from the
pairwise probabilities of the components, to decide whether an integral that
returns exactly zero may be taken as zero.

**Use this method:** :doc:`/system` · :doc:`/notebooks/ex_system_reliability` · :doc:`/api/reliability`

For coordinate conventions, see :doc:`notation`.
