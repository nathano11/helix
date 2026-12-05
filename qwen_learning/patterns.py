"""Bounded exact polynomial hypotheses with a separate finite holdout check.

Fitting inspects only training values. A failed holdout never triggers another
fit. Passing supplied examples validates that finite contract, not a universal
law or the accuracy of unobserved predictions. No generated formula is run.
"""
from __future__ import annotations

import copy
from fractions import Fraction
import math

KIND = "numeric_pattern_fit"
VERIFY = "independent_rational_holdout"
MAX_POINTS = 32
MAX_X = 10_000
MAX_Y = 10**9
MAX_DEGREE = 3


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError(f"{name} requires exactly {sorted(expected)}")


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} through {high}")
    return value


def validate_pattern_job(job):
    _keys(job, ("kind", "problem", "budget", "verify"), "pattern job")
    if job["kind"] != KIND or job["verify"] != VERIFY:
        raise ValueError("Unsupported pattern kind or verification contract")
    _keys(job["problem"], ("training", "validation", "predict_x", "max_degree"), "pattern problem")
    _keys(job["budget"], ("max_evaluations", "timeout_ms"), "budget")
    _integer(job["budget"]["max_evaluations"], 1, 100_000, "max_evaluations")
    _integer(job["budget"]["timeout_ms"], 1, 30_000, "timeout_ms")
    problem = job["problem"]
    degree = _integer(problem["max_degree"], 0, MAX_DEGREE, "max_degree")
    inputs = {}
    for label in ("training", "validation"):
        points = problem[label]
        if type(points) is not list or not 3 <= len(points) <= MAX_POINTS:
            raise ValueError(f"{label} requires 3..{MAX_POINTS} observations")
        coordinates = set()
        for point in points:
            _keys(point, ("x", "y"), label + " point")
            x = _integer(point["x"], -MAX_X, MAX_X, "x")
            _integer(point["y"], -MAX_Y, MAX_Y, "y")
            if x in coordinates:
                raise ValueError(f"Duplicate {label} x coordinate")
            coordinates.add(x)
        inputs[label] = coordinates
    if inputs["training"] & inputs["validation"]:
        raise ValueError("Training and validation x coordinates must be disjoint")
    if len(problem["training"]) < degree + 2:
        raise ValueError("Need at least max_degree+2 training points; reject interpolation-only fits")
    predict = problem["predict_x"]
    if type(predict) is not list or not 1 <= len(predict) <= 16:
        raise ValueError("predict_x requires 1..16 coordinates")
    for x in predict:
        _integer(x, -MAX_X, MAX_X, "prediction x")
    if len(set(predict)) != len(predict):
        raise ValueError("Duplicate prediction x coordinate")
    return copy.deepcopy(job)


def pattern_strategies():
    return ("lagrange", "newton")


def _multiply_linear(coefficients, root, budget):
    result = [Fraction(0)] * (len(coefficients) + 1)
    for i, coefficient in enumerate(coefficients):
        budget.tick()
        result[i] -= root * coefficient
        result[i + 1] += coefficient
    return result


def _lagrange(points, budget):
    result = [Fraction(0)] * len(points)
    for i, point in enumerate(points):
        basis, denominator = [Fraction(1)], 1
        for j, other in enumerate(points):
            if i != j:
                basis = _multiply_linear(basis, other["x"], budget)
                budget.tick()
                denominator *= point["x"] - other["x"]
        for power, coefficient in enumerate(basis):
            budget.tick()
            result[power] += coefficient * Fraction(point["y"], denominator)
    return result


def _newton(points, budget):
    differences = [Fraction(point["y"]) for point in points]
    for width in range(1, len(points)):
        for i in range(len(points) - 1, width - 1, -1):
            budget.tick()
            differences[i] = (differences[i] - differences[i - 1]) / (points[i]["x"] - points[i - width]["x"])
    result, basis = [Fraction(0)] * len(points), [Fraction(1)]
    for i, coefficient in enumerate(differences):
        for power, value in enumerate(basis):
            budget.tick()
            result[power] += coefficient * value
        if i + 1 < len(points):
            basis = _multiply_linear(basis, points[i]["x"], budget)
    return result


def _horner(coefficients, x, budget):
    value = Fraction(0)
    for coefficient in reversed(coefficients):
        budget.tick()
        value = value * x + coefficient
    return value


def _wire(number):
    return [number.numerator, number.denominator]


def solve_pattern(job, strategy, budget):
    """Select the first training-consistent degree, without inspecting holdout y.

    `budget` is duck-typed: tick() counts bounded arithmetic work and may raise
    the dispatcher's BudgetExhausted exception. No budget exception is swallowed.
    """
    job = validate_pattern_job(job)
    if strategy not in pattern_strategies():
        raise ValueError("Unsupported pattern strategy")
    problem = job["problem"]
    training = sorted(problem["training"], key=lambda point: point["x"])
    interpolate = _newton if strategy == "newton" else _lagrange
    for degree in range(problem["max_degree"] + 1):
        coefficients = interpolate(training[:degree + 1], budget)
        if not all(_horner(coefficients, point["x"], budget) == point["y"] for point in training):
            continue
        while len(coefficients) > 1 and coefficients[-1] == 0:
            coefficients.pop()
        return {"model": {"family": "polynomial", "degree": len(coefficients) - 1,
                          "coefficients": [_wire(value) for value in coefficients]},
                "predictions": [{"x": x, "y": _wire(_horner(coefficients, x, budget))} for x in problem["predict_x"]],
                "claim": "finite_validation_only"}
    return {"model": None, "predictions": [], "claim": "no_training_fit"}


def _read_fraction(value):
    if type(value) is not list or len(value) != 2 or any(type(x) is not int for x in value):
        raise ValueError("Rational values require integer [numerator, denominator]")
    numerator, denominator = value
    if denominator <= 0 or abs(numerator).bit_length() > 256 or denominator.bit_length() > 256:
        raise ValueError("Rational representation exceeds bounds")
    if math.gcd(numerator, denominator) != 1:
        raise ValueError("Rational representation must be reduced")
    return Fraction(numerator, denominator)


def _direct_power_sum(coefficients, x, budget):
    # Independent evaluation path: direct monomials, not solver interpolation
    # or Horner evaluation. All terms are exact rational arithmetic.
    terms = []
    for power, coefficient in enumerate(coefficients):
        budget.tick()
        terms.append(coefficient * (x ** power))
    return sum(terms, Fraction(0))


def verify_pattern(job, candidate, budget):
    """Check exact supplied observations and arithmetic, never extrapolation."""
    try:
        job = validate_pattern_job(job)
        _keys(candidate, ("model", "predictions", "claim"), "candidate")
        if candidate["model"] is None:
            return False, "No polynomial in the bounded family fit the training data"
        if candidate["claim"] != "finite_validation_only":
            raise ValueError("Candidate claim exceeds finite validation scope")
        model = candidate["model"]
        _keys(model, ("family", "degree", "coefficients"), "model")
        if model["family"] != "polynomial":
            raise ValueError("Unsupported pattern family")
        degree = _integer(model["degree"], 0, job["problem"]["max_degree"], "degree")
        if type(model["coefficients"]) is not list or len(model["coefficients"]) != degree + 1:
            raise ValueError("Wrong coefficient count")
        coefficients = [_read_fraction(value) for value in model["coefficients"]]
        if degree > 0 and coefficients[-1] == 0:
            raise ValueError("Noncanonical polynomial degree")
        predictions = candidate["predictions"]
        if type(predictions) is not list or len(predictions) != len(job["problem"]["predict_x"]):
            raise ValueError("Prediction count mismatch")
        for prediction, x in zip(predictions, job["problem"]["predict_x"]):
            _keys(prediction, ("x", "y"), "prediction")
            if type(prediction["x"]) is not int or prediction["x"] != x:
                raise ValueError("Prediction coordinate mismatch")
            if _read_fraction(prediction["y"]) != _direct_power_sum(coefficients, x, budget):
                return False, "Prediction arithmetic mismatch"
        for label in ("training", "validation"):
            for point in job["problem"][label]:
                if _direct_power_sum(coefficients, point["x"], budget) != point["y"]:
                    return False, f"Exact {label} observation mismatch; no alternative is selected after validation"
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        return False, str(exc)
    return True, "Exact fit to all supplied training and held-out observations; predictions remain unverified hypotheses, not universal laws"


def pattern_schema():
    integer_x = {"type": "integer", "minimum": -MAX_X, "maximum": MAX_X}
    point = {"type": "object", "additionalProperties": False, "required": ["x", "y"], "properties": {"x": integer_x, "y": {"type": "integer", "minimum": -MAX_Y, "maximum": MAX_Y}}}
    observations = {"type": "array", "minItems": 3, "maxItems": MAX_POINTS, "items": point}
    return {"type": "object", "additionalProperties": False, "required": ["kind", "problem", "budget", "verify"], "properties": {
        "kind": {"type": "string", "const": KIND},
        "verify": {"type": "string", "const": VERIFY},
        "problem": {"type": "object", "additionalProperties": False, "required": ["training", "validation", "predict_x", "max_degree"], "properties": {
            "training": observations, "validation": observations,
            "predict_x": {"type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True, "items": integer_x},
            "max_degree": {"type": "integer", "minimum": 0, "maximum": MAX_DEGREE}}},
        "budget": {"type": "object", "additionalProperties": False, "required": ["max_evaluations", "timeout_ms"], "properties": {
            "max_evaluations": {"type": "integer", "minimum": 1, "maximum": 100_000},
            "timeout_ms": {"type": "integer", "minimum": 1, "maximum": 30_000}}}}}
