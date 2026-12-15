"""Generate reference values for the asymmetric logistic copula tests.

The values come from the closed-form CDF only, evaluated in mpmath:
C(u, v) = exp(-V(x, y)) with x = -log u, y = -log v and
V = (1 - t1) x + (1 - t2) y + ((t1 x)^(1/alpha) + (t2 y)^(1/alpha))^alpha.
The conditional CDF dC/du and the density d2C/du dv are mpmath numerical
derivatives of that CDF, so they do not share the derivative formulas of
the implementation. Each value is computed at two working precisions and
kept only if they agree; otherwise the precision is raised. Inputs are the
exact doubles of the test grid, stored as hexadecimal floats.

Kendall's tau is int_0^1 w(1 - w) A''(w) / A(w) dw with the closed-form
second derivative of the Pickands function A(w) = V(1 - w, w). It is
integrated twice, in w and in log(w / (1 - w)), with different breakpoints;
the value is kept only if both agree at two precisions.

Run from the repository root (requires mpmath, ``pip install mpmath``)::

    python scripts/generate_asymmetric_logistic_reference.py
"""

import argparse
import json
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests/data/asymmetric_logistic_reference.json"

PARAMETERS = [
    (0.5, 0.8, 0.4),
    (0.05, 0.99, 0.05),
    (0.95, 0.3, 0.8),
    (0.3, 1.0, 0.6),
    (0.02, 1.0, 1.0),
    (0.7, 0.15, 0.85),
]
LEVELS = [1e-12, 1e-6, 0.01, 0.3, 0.5, 0.9, 1 - 1e-6, 1 - 1e-12]
KENDALL_PARAMETERS = PARAMETERS + [
    (0.4, 1e-6, 1.0),
    (0.9, 1e-8, 1.0),
    (0.1, 1e-4, 1.0),
    (0.02, 1e-3, 1.0),
    (0.02, 1.0, 1e-3),
    (0.001, 0.02, 1.0),
    (0.001, 0.9, 0.8),
    (0.3, 1e-12, 1e-12),
]
AGREEMENT = mp.mpf("1e-25")
START_DIGITS, MAX_DIGITS = 50, 1600


def copula_cdf(alpha, t1, t2, u, v):
    """Closed-form CDF at the current mpmath precision."""
    x, y = -mp.log(u), -mp.log(v)
    sum_of_powers = (t1 * x) ** (1 / alpha) + (t2 * y) ** (1 / alpha)
    return mp.exp(-((1 - t1) * x + (1 - t2) * y + sum_of_powers**alpha))


def evaluate(parameters, u, v, digits):
    """Return C, dC/du and d2C/du dv at ``digits`` decimal digits."""
    with mp.workdps(digits):
        alpha, t1, t2 = (mp.mpf(p) for p in parameters)
        u, v = mp.mpf(u), mp.mpf(v)

        def cdf(s, w):
            return copula_cdf(alpha, t1, t2, s, w)

        return (
            cdf(u, v),
            mp.diff(lambda s: cdf(s, v), u),
            mp.diff(cdf, (u, v), (1, 1)),
        )


def agreed(parameters, u, v):
    """Raise the precision until two precisions agree; None if they never do."""
    digits = START_DIGITS
    while digits <= MAX_DIGITS:
        low = evaluate(parameters, u, v, digits)
        high = evaluate(parameters, u, v, 2 * digits)
        if all(h > 0 and abs(lo - h) <= AGREEMENT * abs(h) for lo, h in zip(low, high)):
            return high, digits
        digits *= 2
    return None, digits


def kendall_tau(parameters, digits, variable):
    """Kendall's tau at ``digits`` decimal digits, in w or in its logit."""
    with mp.workdps(digits):
        alpha, t1, t2 = (mp.mpf(p) for p in parameters)
        r = 1 / alpha

        def pickands(w, x):
            # A(w) and the sum of powers M, with x = 1 - w
            m = (t1 * x) ** r + (t2 * w) ** r
            return (1 - t1) * x + (1 - t2) * w + m**alpha, m

        if variable == "logit":
            # (w (1 - w))^2 A''(w) / A(w) in s = log(w / (1 - w))
            def integrand(s):
                w, x = 1 / (1 + mp.exp(-s)), 1 / (1 + mp.exp(s))
                a, m = pickands(w, x)
                p, q = (t1 * x) ** r, (t2 * w) ** r
                return (r - 1) * p * q * m ** (alpha - 2) / a

            centre = mp.log(t1 / t2)
            steps = (-30, -10, -5, -2, -1, 0, 1, 2, 5, 10, 30)
            inner = sorted({centre + alpha * k for k in steps} | {mp.mpf(0)})
            return mp.quad(integrand, [-mp.inf, *inner, mp.inf])

        # w (1 - w) A''(w) / A(w), with A'' in closed form
        def integrand(w):
            x = 1 - w
            a, m = pickands(w, x)
            return (r - 1) * (t1 * t2) ** r * (w * x) ** (r - 1) * m ** (alpha - 2) / a

        odds = t1 / t2
        inner = [odds * 10**k / (1 + odds * 10**k) for k in mp.linspace(-4, 4, 33)]
        return mp.quad(integrand, [0, *inner, 1])


def agreed_tau(parameters):
    """Raise the precision until both integrals agree at two precisions."""
    digits = START_DIGITS
    while digits <= MAX_DIGITS:
        high = kendall_tau(parameters, 2 * digits, "logit")
        others = (
            kendall_tau(parameters, digits, "logit"),
            kendall_tau(parameters, digits, "w"),
            kendall_tau(parameters, 2 * digits, "w"),
        )
        if all(abs(value - high) <= AGREEMENT * abs(high) for value in others):
            return high, digits
        digits *= 2
    return None, digits


def generate():
    """Return the reference records and the number of dropped points."""
    cases, dropped = [], 0
    for parameters in PARAMETERS:
        points = []
        for u in LEVELS:
            for v in LEVELS:
                values, digits = agreed(parameters, u, v)
                if values is None:
                    dropped += 1
                    continue
                cdf, conditional, density = values
                points.append(
                    {
                        "u": float.hex(u),
                        "v": float.hex(v),
                        "log_cdf": mp.nstr(mp.log(cdf), 20),
                        "log_conditional": mp.nstr(mp.log(conditional), 20),
                        "log_density": mp.nstr(mp.log(density), 20),
                        "digits": digits,
                    }
                )
        alpha, t1, t2 = parameters
        cases.append({"alpha": alpha, "t1": t1, "t2": t2, "points": points})
    taus = []
    for parameters in KENDALL_PARAMETERS:
        tau, digits = agreed_tau(parameters)
        if tau is None:
            dropped += 1
            continue
        alpha, t1, t2 = parameters
        taus.append(
            {
                "alpha": alpha,
                "t1": t1,
                "t2": t2,
                "tau": mp.nstr(tau, 20),
                "digits": digits,
            }
        )
    return cases, taus, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cases, taus, dropped = generate()
    data = {
        "description": (
            "Asymmetric logistic copula: log CDF from the closed form, log "
            "conditional CDF dC/du and log density from mpmath numerical "
            "derivatives of it, and Kendall's tau from the closed-form second "
            "derivative of the Pickands function; generated by "
            "scripts/generate_asymmetric_logistic_reference.py"
        ),
        "mpmath_version": mp.__version__,
        "agreement": str(AGREEMENT),
        "cases": cases,
        "kendall_tau": taus,
    }
    args.output.write_text(json.dumps(data, indent=1) + "\n")
    kept = sum(len(case["points"]) for case in cases)
    print(
        f"Wrote {kept} points and {len(taus)} Kendall tau values to "
        f"{args.output}; {dropped} dropped"
    )


if __name__ == "__main__":
    main()
