"""Continuous copula specifications, independent of physical marginals."""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.stats import norm, t, multivariate_normal, multivariate_t

__all__ = [
    "Copula",
    "GaussianCopula",
    "StudentTCopula",
    "FrankCopula",
    "AsymmetricLogisticCopula",
    "IndependentCopula",
]

_EPS = np.finfo(float).eps
_TINY = np.finfo(float).tiny
_LOG_TINY = float(np.log(_TINY))
_BELOW_ONE = np.nextafter(1.0, 0.0)
_MAX_NEWTON = 200


_RandomSeed = (
    int
    | np.integer
    | Sequence[int]
    | np.ndarray
    | np.random.SeedSequence
    | np.random.BitGenerator
    | np.random.Generator
    | None
)


def _points(points, dimension, interior=False):
    points = np.asarray(points, dtype=float)
    if points.ndim not in (1, 2) or points.shape[-1] != dimension:
        raise ValueError(f"Expected a point or rows of points of dimension {dimension}")
    if not np.all(np.isfinite(points)):
        raise ValueError("Copula coordinates must be finite")
    if interior:
        bad = (points <= 0) | (points >= 1)
    else:
        bad = (points < 0) | (points > 1)
    if np.any(bad):
        raise ValueError(
            "Copula probabilities outside the supported unit interval; "
            "transforms and densities require strictly interior probabilities"
        )
    return points


def _order(order, dimension):
    if order is None:
        return np.arange(dimension)
    values = np.asarray(order)
    if (
        values.shape != (dimension,)
        or values.dtype.kind not in "iu"
        or sorted(values.tolist()) != list(range(dimension))
    ):
        raise ValueError("order must be a permutation of variable indices")
    return values.astype(int)


def _sample_size(size):
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
        raise ValueError("size must be a nonnegative integer")
    return int(size)


class Copula:
    """Interface for continuous dependence on the unit cube.

    Coordinates and returned samples follow the original marginal order.
    Subclasses provide cdf, logpdf, rosenblatt and inverse_rosenblatt. The
    Rosenblatt maps take/return uniform coordinates, not normal scores.
    """

    elliptical = False

    def pdf(self, probabilities: ArrayLike) -> float | np.ndarray:
        """Evaluate the copula density at interior uniform coordinates.

        Parameters
        ----------
        probabilities : array_like, shape (dimension,) or (n_points, dimension)
            Marginal probabilities strictly between zero and one, in original order.

        Returns
        -------
        float or ndarray, shape (n_points,)
            Density for one point or one value per row of points.

        Raises
        ------
        ValueError
            If the coordinates have an invalid shape or lie outside the interior.
        """
        return np.exp(self.logpdf(probabilities))

    def rvs(self, size: int = 1, seed: _RandomSeed = None) -> np.ndarray:
        """Sample rows using a local NumPy random generator.

        Parameters
        ----------
        size : int, default 1
            Nonnegative number of observations.
        seed : int, sequence of int, SeedSequence, BitGenerator, Generator, optional
            Input to ``numpy.random.default_rng``. A supplied generator is reused
            and advances; other seeds construct a local generator.

        Returns
        -------
        ndarray, shape (size, dimension)
            Uniform marginal coordinates with this copula's dependence.
        """
        rng = np.random.default_rng(seed)
        # Exclude representable endpoints for inverse conditional transforms.
        q = rng.uniform(
            np.finfo(float).eps,
            1 - np.finfo(float).eps,
            (_sample_size(size), self.dimension),
        )
        return self.inverse_rosenblatt(q)


class GaussianCopula(Copula):
    """Gaussian copula specified by latent normal correlation R.

    R is not generally the physical Pearson correlation of the marginals.
    A finite, symmetric, positive-definite matrix with unit diagonal is required.

    Parameters
    ----------
    correlation : array_like, shape (dimension, dimension)
        Latent normal correlation, copied and validated at construction.
    """

    elliptical = True

    def __init__(self, correlation: ArrayLike) -> None:
        matrix = np.array(correlation, dtype=float, copy=True)
        if (
            matrix.ndim != 2
            or matrix.shape[0] == 0
            or matrix.shape[0] != matrix.shape[1]
            or not np.all(np.isfinite(matrix))
        ):
            raise ValueError("Copula correlation must be a finite square matrix")
        if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12):
            raise ValueError("Copula correlation must be symmetric")
        if not np.allclose(np.diag(matrix), 1, rtol=0, atol=1e-12):
            raise ValueError("Copula correlation must have unit diagonal")
        matrix = (matrix + matrix.T) / 2
        np.fill_diagonal(matrix, 1)
        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError("Copula correlation must be positive definite") from error
        self._correlation = matrix
        self.dimension = len(matrix)

    @property
    def correlation(self) -> np.ndarray:
        """Copy of the latent correlation (shape matrix for Student-t)."""
        return self._correlation.copy()

    @property
    def kendall_tau(self) -> np.ndarray:
        """Pairwise Kendall rank correlation implied by this elliptical copula."""
        return 2 / np.pi * np.arcsin(self._correlation)

    @classmethod
    def from_kendall_tau(cls, tau: ArrayLike, **kwargs: Any) -> Self:
        """Construct from rank correlations, validating the resulting shape.

        Parameters
        ----------
        tau : array_like, shape (dimension, dimension)
            Finite Kendall rank correlations in [-1, 1]. The transformed latent
            matrix must be symmetric positive definite with a unit diagonal.
        **kwargs
            Additional subclass constructor arguments, such as ``df`` for
            :class:`StudentTCopula`.

        Returns
        -------
        GaussianCopula
            An instance of the class on which this method was called.
        """
        tau = np.asarray(tau, dtype=float)
        if not np.all(np.isfinite(tau)) or np.any(np.abs(tau) > 1):
            raise ValueError("Kendall tau must be finite and in [-1, 1]")
        return cls(np.sin(np.pi * tau / 2), **kwargs)

    def logpdf(self, probabilities: ArrayLike) -> float | np.ndarray:
        """Evaluate log density at interior uniform coordinates.

        Parameters
        ----------
        probabilities : array_like, shape (dimension,) or (n_points, dimension)
            Marginal probabilities strictly between zero and one, in original order.

        Returns
        -------
        float or ndarray, shape (n_points,)
            Log density for one point or one value per row of points.
        """
        p = _points(probabilities, self.dimension, interior=True)
        z = norm.ppf(p)
        return multivariate_normal.logpdf(z, cov=self._correlation) - np.sum(
            norm.logpdf(z), axis=-1
        )

    def cdf(self, probabilities: ArrayLike, **kwargs: Any) -> float | np.ndarray:
        """Evaluate the copula CDF, including unit-cube boundaries.

        Parameters
        ----------
        probabilities : array_like, shape (dimension,) or (n_points, dimension)
            Marginal probabilities in [0, 1], in original order.
        **kwargs
            Keyword arguments forwarded to SciPy's multivariate CDF integration.

        Returns
        -------
        float or ndarray, shape (n_points,)
            Cumulative probability for one point or one value per row of points.
        """
        p = _points(probabilities, self.dimension)

        def one(row):
            if np.any(row == 0):
                return 0.0
            active = np.flatnonzero(row < 1)
            if len(active) == 0:
                return 1.0
            if len(active) == 1:
                return float(row[active[0]])
            return float(
                multivariate_normal.cdf(
                    norm.ppf(row[active]),
                    cov=self._correlation[np.ix_(active, active)],
                    **kwargs,
                )
            )

        return one(p) if p.ndim == 1 else np.array([one(row) for row in p])

    def rosenblatt(
        self, probabilities: ArrayLike, order: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        """Map dependent uniforms to independent conditional uniforms.

        Parameters
        ----------
        probabilities : array_like, shape (dimension,) or (n_points, dimension)
            Interior uniform marginal coordinates in original order.
        order : sequence of int, optional
            Conditioning permutation; the default is original marginal order.

        Returns
        -------
        ndarray
            Conditional uniforms with the input shape. Column ``order[k]`` holds
            the k-th conditional innovation, so original column labels are retained.

        Raises
        ------
        ValueError
            If coordinates, conditioning order or computed probabilities are invalid.
        """
        p = _points(probabilities, self.dimension, interior=True)
        ids = _order(order, self.dimension)
        L = np.linalg.cholesky(self._correlation[np.ix_(ids, ids)])
        z = np.linalg.solve(L, norm.ppf(p)[..., ids].T).T
        result = np.empty_like(p)
        result[..., ids] = norm.cdf(z)
        return _points(result, self.dimension, interior=True)

    def inverse_rosenblatt(
        self, probabilities: ArrayLike, order: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        """Map independent conditional uniforms to dependent marginals.

        Parameters
        ----------
        probabilities : array_like, shape (dimension,) or (n_points, dimension)
            Interior independent uniforms in original column positions.
        order : sequence of int, optional
            Conditioning permutation used by :meth:`rosenblatt`.

        Returns
        -------
        ndarray
            Dependent uniform marginal coordinates, with the input shape and order.
        """
        q = _points(probabilities, self.dimension, interior=True)
        ids = _order(order, self.dimension)
        L = np.linalg.cholesky(self._correlation[np.ix_(ids, ids)])
        result = np.empty_like(q)
        result[..., ids] = norm.cdf(norm.ppf(q)[..., ids] @ L.T)
        return _points(result, self.dimension, interior=True)


class IndependentCopula(GaussianCopula):
    """Product copula of the specified dimension.

    Parameters
    ----------
    dimension : int
        Positive number of independent uniform coordinates.
    """

    def __init__(self, dimension: int) -> None:
        dimension = _sample_size(dimension)
        if dimension == 0:
            raise ValueError("dimension must be positive")
        super().__init__(np.eye(dimension))

    def cdf(self, probabilities: ArrayLike, **kwargs: Any) -> float | np.ndarray:
        return np.prod(_points(probabilities, self.dimension), axis=-1)

    @classmethod
    def from_kendall_tau(cls, tau: ArrayLike, **kwargs: Any) -> Self:
        matrix = GaussianCopula.from_kendall_tau(tau).correlation
        if kwargs or not np.array_equal(matrix, np.eye(len(matrix))):
            raise ValueError("IndependentCopula requires identity Kendall correlation")
        return cls(len(matrix))


class StudentTCopula(GaussianCopula):
    """Student-t copula with latent shape R and positive degrees of freedom.

    Identity R does not imply independence: coordinates share a random scale.
    The shape is not a physical Pearson correlation matrix. df need not exceed
    two, since arbitrary physical marginals can have finite moments regardless
    of the latent t representative's moments.

    Parameters
    ----------
    correlation : array_like, shape (dimension, dimension)
        Finite symmetric positive-definite latent shape with unit diagonal.
    df : float
        Finite positive degrees of freedom of the latent Student-t law.
    """

    def __init__(self, correlation: ArrayLike, df: float) -> None:
        super().__init__(correlation)
        if not np.isfinite(df) or df <= 0:
            raise ValueError("df must be finite and positive")
        self.df = float(df)

    def logpdf(self, probabilities: ArrayLike) -> float | np.ndarray:
        p = _points(probabilities, self.dimension, interior=True)
        w = t.ppf(p, self.df)
        return multivariate_t.logpdf(w, shape=self._correlation, df=self.df) - np.sum(
            t.logpdf(w, self.df), axis=-1
        )

    def cdf(self, probabilities: ArrayLike, **kwargs: Any) -> float | np.ndarray:
        p = _points(probabilities, self.dimension)

        def one(row):
            if np.any(row == 0):
                return 0.0
            active = np.flatnonzero(row < 1)
            if len(active) == 0:
                return 1.0
            if len(active) == 1:
                return float(row[active[0]])
            return float(
                multivariate_t.cdf(
                    t.ppf(row[active], self.df),
                    df=self.df,
                    shape=self._correlation[np.ix_(active, active)],
                    **kwargs,
                )
            )

        return one(p) if p.ndim == 1 else np.array([one(row) for row in p])

    def rosenblatt(
        self, probabilities: ArrayLike, order: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        p = _points(probabilities, self.dimension, interior=True)
        ids = _order(order, self.dimension)
        L = np.linalg.cholesky(self._correlation[np.ix_(ids, ids)])
        z = np.linalg.solve(L, t.ppf(p, self.df)[..., ids].T).T
        result = np.empty_like(p)
        for k, i in enumerate(ids):
            scale = np.sqrt(
                (self.df + np.sum(z[..., :k] ** 2, axis=-1)) / (self.df + k)
            )
            result[..., i] = t.cdf(z[..., k] / scale, self.df + k)
        return _points(result, self.dimension, interior=True)

    def inverse_rosenblatt(
        self, probabilities: ArrayLike, order: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        q = _points(probabilities, self.dimension, interior=True)
        ids = _order(order, self.dimension)
        L = np.linalg.cholesky(self._correlation[np.ix_(ids, ids)])
        z = np.empty_like(q)
        for k, i in enumerate(ids):
            scale = np.sqrt(
                (self.df + np.sum(z[..., :k] ** 2, axis=-1)) / (self.df + k)
            )
            z[..., k] = scale * t.ppf(q[..., i], self.df + k)
        result = np.empty_like(q)
        result[..., ids] = t.cdf(z @ L.T, self.df)
        return _points(result, self.dimension, interior=True)


class FrankCopula(Copula):
    """Bivariate Frank copula; theta=0 gives independence.

    This initial implementation supports finite ``abs(theta) <= 30`` to keep the
    exponential conditional formulas resolved in double precision.

    Parameters
    ----------
    theta : float
        Finite bivariate Frank dependence parameter, including zero for
        independence. The implementation requires ``abs(theta) <= 30``.
    """

    dimension = 2

    def __init__(self, theta: float) -> None:
        if not np.isfinite(theta) or abs(theta) > 30:
            raise ValueError("Frank theta must be finite with |theta| <= 30")
        self.theta = float(theta)

    def cdf(self, probabilities: ArrayLike) -> float | np.ndarray:
        """Return the bivariate CDF on the closed unit square.

        ``probabilities`` has shape ``(2,)`` or ``(n_points, 2)``. Return a scalar
        or one probability per row; coordinates must be finite and in [0, 1].
        """
        p = _points(probabilities, 2)
        if self.theta == 0:
            return np.prod(p, axis=-1)
        # Radial symmetry avoids cancellation near the upper-right corner.
        reflected = np.sum(p, axis=-1) > 1
        offset = np.where(reflected, np.sum(p, axis=-1) - 1, 0)
        p = np.where(reflected[..., None], 1 - p, p)
        a = np.expm1(-self.theta * p)
        return (
            offset
            - np.log1p(a[..., 0] * (a[..., 1] / np.expm1(-self.theta))) / self.theta
        )

    def _denominator(self, p):
        if self.theta > 1:
            a = np.exp(-self.theta * p)
            return -(
                a[..., 0] + a[..., 1] - a[..., 0] * a[..., 1] - np.exp(-self.theta)
            )
        a = np.expm1(-self.theta * p)
        return np.expm1(-self.theta) + a[..., 0] * a[..., 1]

    def logpdf(self, probabilities: ArrayLike) -> float | np.ndarray:
        """Return log density in the interior of the unit square.

        ``probabilities`` has shape ``(2,)`` or ``(n_points, 2)`` with coordinates
        strictly between zero and one. Return one log density per point.
        """
        p = _points(probabilities, 2, interior=True)
        if self.theta == 0:
            return np.zeros(p.shape[:-1])
        th = self.theta
        D = np.expm1(-th)
        return (
            np.log(abs(th))
            + np.log(abs(D))
            - th * np.sum(p, axis=-1)
            - 2 * np.log(np.abs(self._denominator(p)))
        )

    def rosenblatt(
        self, probabilities: ArrayLike, order: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        """Map dependent uniforms to independent conditional uniforms.

        ``probabilities`` has shape ``(2,)`` or ``(n_points, 2)`` and lies strictly
        inside the unit square. ``order`` is ``[0, 1]`` by default or ``[1, 0]``.
        The result retains the input shape and original coordinate positions.
        """
        p = _points(probabilities, 2, interior=True)
        i, j = _order(order, 2)
        result = p.copy()
        if self.theta != 0:
            a = np.exp(-self.theta * p[..., i])
            b = np.expm1(-self.theta * p[..., j])
            result[..., j] = a * b / self._denominator(p)
        return _points(result, 2, interior=True)

    def inverse_rosenblatt(
        self, probabilities: ArrayLike, order: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        """Invert the conditional uniform map for the same conditioning order.

        The input, output and ordering contracts match :meth:`rosenblatt`;
        input uniforms are independent and output marginals have Frank dependence.
        """
        q = _points(probabilities, 2, interior=True)
        i, j = _order(order, 2)
        result = q.copy()
        if self.theta != 0:
            a = np.exp(-self.theta * q[..., i])
            denominator = a * (1 - q[..., j]) + q[..., j]
            if abs(self.theta) > 1:
                numerator = a * (1 - q[..., j]) + q[..., j] * np.exp(-self.theta)
                result[..., j] = (np.log(denominator) - np.log(numerator)) / self.theta
            else:
                b = q[..., j] * np.expm1(-self.theta) / denominator
                result[..., j] = -np.log1p(b) / self.theta
        return _points(result, 2, interior=True)


class AsymmetricLogisticCopula(Copula):
    r"""Bivariate asymmetric logistic extreme-value copula (Tawn, 1988).

    With :math:`x = -\log u` and :math:`y = -\log v`, the copula is
    :math:`C(u, v) = \exp\{-V(x, y)\}` with exponent function

    .. math::

        V(x, y) = (1 - t_1) x + (1 - t_2) y
        + \left\{(t_1 x)^{1/\alpha} + (t_2 y)^{1/\alpha}\right\}^{\alpha}.

    Unless it is independent, the copula has upper tail dependence; it has no
    lower tail dependence. The weights ``t1`` and ``t2`` make it asymmetric:
    exchanging the variables is the same as exchanging ``t1`` and ``t2``.
    ``alpha=1``, ``t1=0`` or ``t2=0`` gives independence, whatever the other
    parameters, and ``t1=t2=1`` the logistic (Gumbel) copula with Gumbel
    parameter ``1/alpha``. In Tawn's notation
    ``r = 1/alpha``.

    Parameters
    ----------
    alpha : float
        Dependence parameter with ``0 < alpha <= 1``; smaller values give
        stronger dependence.
    t1, t2 : float
        Asymmetry weights in ``[0, 1]`` of the first and second variable.

    Notes
    -----
    Probabilities and densities are evaluated in log space. Conditional
    probabilities within one double spacing of 1 cannot be represented, so
    :meth:`rosenblatt` and :meth:`inverse_rosenblatt` return values clipped
    to ``[tiny, nextafter(1, 0)]``; in the joint upper tail the conditioned
    coordinate needs ``1 - v`` much smaller than ``1 - u`` and loses
    resolution first. :meth:`rvs` uses the exact mixture representation
    (Tawn, 1990; Stephenson, 2003) with Kanter's (1975) positive stable
    variable.
    """

    dimension = 2

    def __init__(self, alpha: float, t1: float, t2: float) -> None:
        if not np.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError(
                "Asymmetric logistic alpha must be finite with 0 < alpha <= 1"
            )
        for name, value in (("t1", t1), ("t2", t2)):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"Asymmetric logistic {name} must be finite with 0 <= {name} <= 1"
                )
        self._alpha = float(alpha)
        self._t = np.array([t1, t2], dtype=float)
        self._independent = alpha == 1 or t1 == 0 or t2 == 0
        with np.errstate(divide="ignore"):
            self._log_t = np.log(self._t)
            self._log_1mt = np.log1p(-self._t)

    @property
    def alpha(self) -> float:
        """Dependence parameter, ``0 < alpha <= 1``."""
        return self._alpha

    @property
    def t1(self) -> float:
        """Asymmetry weight of the first variable."""
        return float(self._t[0])

    @property
    def t2(self) -> float:
        """Asymmetry weight of the second variable."""
        return float(self._t[1])

    @property
    def upper_tail_dependence(self) -> float:
        r"""Upper tail dependence coefficient.

        :math:`\lambda_U = t_1 + t_2 - (t_1^{1/\alpha} + t_2^{1/\alpha})^\alpha`,
        between zero and ``min(t1, t2)``. The lower tail dependence is zero.
        """
        if self._independent:
            return 0.0
        small, large = np.sort(self._t)
        excess = large * np.expm1(
            self._alpha * np.log1p((small / large) ** (1 / self._alpha))
        )
        return float(small - excess)

    @property
    def kendall_tau(self) -> float:
        r"""Kendall rank correlation, by quadrature of the Pickands function.

        With :math:`A(w) = V(1 - w, w)`,
        :math:`\tau = \int_0^1 w(1 - w)/A(w)\,\mathrm{d}A'(w)`. On
        :math:`x + y = 1`, :math:`w(1 - w)A''(w) = -V_{xy}`, which is positive
        and evaluated in logarithms. The integral is taken in
        :math:`s = \log\{w/(1 - w)\}`, where the curvature of :math:`A` is
        concentrated within a few ``alpha`` of :math:`\log(t_1/t_2)`.
        """
        if self._independent:
            return 0.0

        def integrand(s):
            log_w = -np.logaddexp(0.0, -s)
            log_x = -np.logaddexp(0.0, s)  # log(1 - w)
            x = np.exp(log_x)
            excess, _, _, log_cross = self._terms(x, np.exp(log_w), 0, -s)
            return np.exp(log_cross + log_w + log_x - np.log(x + excess))

        centre = self._log_t[0] - self._log_t[1]
        points = centre + self._alpha * np.array([-30.0, -5.0, 0.0, 5.0, 30.0])
        # Beyond |s| = 40 the integrand is below about exp(-40) of its peak;
        # beyond |s| = 740, w or 1 - w is no longer a nonzero double.
        lower = max(min(-40.0, points[0] - 1.0), -740.0)
        upper = min(max(40.0, points[-1] + 1.0), 740.0)
        value, _ = quad(
            integrand,
            lower,
            upper,
            points=points,
            epsabs=0.0,
            epsrel=1e-12,
            limit=400,
        )
        return float(value)

    def _terms(self, yi, yj, i, log_ratio=None):
        """Return V - y_i, log dV/dy_i, log dV/dy_j and log(-d2V/dy_i dy_j).

        ``yi`` and ``yj`` are positive exponential-scale coordinates of the
        conditioning variable ``i`` and the other variable. Written in ratios
        so that no term cancels. ``log_ratio``, log(yi / yj), may be passed
        when it is known exactly or the ratio would overflow.
        """
        j = 1 - i
        a = self._alpha
        if log_ratio is None:
            log_ratio = np.log(yi / yj)
        # d is the log ratio of the two components of the sum of powers.
        d = (self._log_t[i] - self._log_t[j] + log_ratio) / a
        log_share_i = -np.logaddexp(0.0, -d)
        log_share_j = -np.logaddexp(0.0, d)
        growth = a * np.logaddexp(0.0, -d)  # log of M^alpha / (t_i y_i)
        tyi = self._t[i] * yi
        # Where t_j y_j dominates, anchor on it: M^alpha = t_j y_j (1 + e^d)^alpha
        # and y_j - t_i y_i > 0.4 y_j, so nothing cancels and expm1 cannot overflow.
        large = growth > 1
        excess = np.where(
            large,
            yj
            - tyi
            + self._t[j] * yj * np.expm1(np.where(large, -a * log_share_j, 0.0)),
            (1 - self._t[j]) * yj + tyi * np.expm1(np.where(large, 0.0, growth)),
        )
        log_vi = self._log_partial(i, log_share_i)
        log_vj = self._log_partial(j, log_share_j)
        log_cross = (
            np.log1p(-a)
            - np.log(a)
            + self._log_t[i]
            + growth
            + log_share_i
            + log_share_j
            - np.log(yj)
        )
        return excess, log_vi, log_vj, log_cross

    def _log_partial(self, k, log_share):
        """Return log dV/dy_k = log(1 - t_k + t_k share_k^(1 - alpha)).

        ``log1p`` keeps relative precision when the derivative is close to 1;
        ``logaddexp`` keeps it when the derivative is small.
        """
        power = (1 - self._alpha) * log_share
        near_one = self._t[k] * np.expm1(power)
        with np.errstate(divide="ignore"):
            return np.where(
                near_one > -0.5,
                np.log1p(near_one),
                np.logaddexp(self._log_1mt[k], self._log_t[k] + power),
            )

    def cdf(self, probabilities: ArrayLike) -> float | np.ndarray:
        """Return the bivariate CDF on the closed unit square.

        Parameters
        ----------
        probabilities : array_like, shape (2,) or (n_points, 2)
            Marginal probabilities in ``[0, 1]``.

        Returns
        -------
        float or ndarray, shape (n_points,)
            Copula probability for one point or one value per row.
        """
        p = _points(probabilities, 2)
        if self._independent:
            return np.prod(p, axis=-1)
        edge = np.any((p == 0) | (p == 1), axis=-1)
        y = -np.log(np.where(edge[..., None], 0.5, p))
        excess, *_ = self._terms(y[..., 0], y[..., 1], 0)
        value = np.where(edge, np.prod(p, axis=-1), np.exp(-(y[..., 0] + excess)))
        return value[()]

    def logpdf(self, probabilities: ArrayLike) -> float | np.ndarray:
        """Return the log density in the interior of the unit square.

        Parameters
        ----------
        probabilities : array_like, shape (2,) or (n_points, 2)
            Marginal probabilities strictly between zero and one.

        Returns
        -------
        float or ndarray, shape (n_points,)
            Log density for one point or one value per row.
        """
        p = _points(probabilities, 2, interior=True)
        if self._independent:
            return np.zeros(p.shape[:-1])
        y = -np.log(p)
        excess, log_v0, log_v1, log_cross = self._terms(y[..., 0], y[..., 1], 0)
        return y[..., 1] - excess + np.logaddexp(log_v0 + log_v1, log_cross)

    def rosenblatt(
        self, probabilities: ArrayLike, order: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        """Map dependent uniforms to independent conditional uniforms.

        Parameters
        ----------
        probabilities : array_like, shape (2,) or (n_points, 2)
            Marginal probabilities strictly between zero and one.
        order : sequence of int, optional
            Conditioning order, ``[0, 1]`` (default) or ``[1, 0]``.

        Returns
        -------
        ndarray
            Same shape and coordinate positions as the input; the second
            variable in ``order`` is replaced by its conditional probability.
        """
        p = _points(probabilities, 2, interior=True)
        i, j = _order(order, 2)
        result = p.copy()
        if not self._independent:
            y = -np.log(p)
            excess, log_vi, *_ = self._terms(y[..., i], y[..., j], i)
            result[..., j] = np.clip(np.exp(log_vi - excess), _TINY, _BELOW_ONE)
        return _points(result, 2, interior=True)

    def inverse_rosenblatt(
        self, probabilities: ArrayLike, order: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        """Invert the conditional uniform map for the same conditioning order.

        The input, output and ordering contracts match :meth:`rosenblatt`.
        The conditional probability is inverted by a safeguarded Newton
        iteration on the logarithm of the exponential-scale coordinate.

        Raises
        ------
        RuntimeError
            If the iteration does not converge.
        """
        q = _points(probabilities, 2, interior=True)
        i, j = _order(order, 2)
        result = q.copy()
        if not self._independent:
            yi = np.atleast_1d(-np.log(q[..., i]))
            target = np.atleast_1d(-np.log(q[..., j]))
            yj = self._solve(yi, target, i).reshape(q.shape[:-1])
            result[..., j] = np.clip(np.exp(-yj), _TINY, _BELOW_ONE)
        return _points(result, 2, interior=True)

    def _solve(self, yi, target, i):
        """Solve V - y_i - log dV/dy_i = target for y_j.

        The left side increases from zero at ``y_j = 0`` and is at least
        ``target`` at ``y_j = y_i + target``. Newton's method runs on its
        logarithm against ``z = log y_j``, which is close to linear at both
        ends, starting from that upper bound. A step that leaves the bracket
        bisects it, or widens it downwards while no point below the root is
        known. A Newton step is also refused when the previous one did not
        halve the residual, and after ``_MAX_NEWTON // 4`` iterations.
        """
        log_target = np.log(target)

        def objective(z):
            yj = np.exp(z)
            excess, log_vi, log_vj, log_cross = self._terms(yi, yj, i)
            total = excess - log_vi
            # Far below the root total underflows; the slope is then rejected.
            with np.errstate(divide="ignore", invalid="ignore"):
                slope = yj * np.exp(np.logaddexp(log_vj, log_cross - log_vi)) / total
                return np.log(total) - log_target, slope

        lower = np.full(yi.shape, _LOG_TINY)
        upper = np.log(yi + target)
        z = upper.copy()
        found = np.zeros(yi.shape, dtype=bool)
        span = np.ones(yi.shape)
        value, slope = objective(z)
        previous = np.full(yi.shape, np.inf)
        converged = value == 0
        for iteration in range(_MAX_NEWTON):
            found |= value < 0
            lower = np.where(value < 0, z, lower)
            upper = np.where(value > 0, z, upper)
            # A slope that underflows gives a non-finite step, which is rejected.
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                newton_step = value / slope
            newton = z - newton_step
            converged |= np.abs(newton_step) <= 4 * _EPS * np.maximum(1.0, np.abs(z))
            use_newton = (
                (newton > lower)
                & (newton < upper)
                & (np.abs(value) <= 0.5 * previous)
                & (iteration < _MAX_NEWTON // 4)
            )
            previous = np.abs(value)
            widen = ~use_newton & ~found
            z_new = np.where(
                use_newton,
                newton,
                np.where(
                    widen,
                    np.maximum(upper - span, _LOG_TINY),
                    lower + 0.5 * (upper - lower),
                ),
            )
            span = np.where(widen, 4 * span, span)
            step = np.abs(z_new - z)
            tolerance = 4 * _EPS * np.maximum(1.0, np.abs(z_new))
            converged |= ((step <= tolerance) & ~widen) | (upper - lower <= tolerance)
            z = np.where(converged, z, z_new)
            if np.all(converged):
                return np.exp(z)
            value, slope = objective(z)
            converged |= value == 0
        raise RuntimeError("Asymmetric logistic inverse conditional did not converge")

    def rvs(self, size: int = 1, seed: _RandomSeed = None) -> np.ndarray:
        """Sample rows exactly using a local NumPy random generator.

        Parameters
        ----------
        size : int, default 1
            Nonnegative number of observations.
        seed : int, sequence of int, SeedSequence, BitGenerator, Generator, optional
            Input to ``numpy.random.default_rng``. A supplied generator is reused
            and advances; other seeds construct a local generator.

        Returns
        -------
        ndarray, shape (size, 2)
            Uniform marginal coordinates with this copula's dependence.
        """
        if self._independent:
            return super().rvs(size, seed)
        n = _sample_size(size)
        rng = np.random.default_rng(seed)
        a = self._alpha
        angle = np.pi * (1.0 - rng.random(n))
        with np.errstate(divide="ignore"):
            # alpha * log S, S positive stable with E[exp(-s S)] = exp(-s**alpha).
            log_stable = (
                a * np.log(np.sin(a * angle))
                - np.log(np.sin(angle))
                + (1 - a)
                * (
                    np.log(np.sin((1 - a) * angle))
                    - np.log(rng.standard_exponential(n))
                )
            )
            # Logarithms of the unit Frechet maxima of the two parts.
            dependent = (
                self._log_t
                + log_stable[:, None]
                - a * np.log(rng.standard_exponential((n, 2)))
            )
            independent = self._log_1mt - np.log(rng.standard_exponential((n, 2)))
        log_frechet = np.maximum(dependent, independent)
        return np.clip(np.exp(-np.exp(-log_frechet)), _TINY, _BELOW_ONE)
