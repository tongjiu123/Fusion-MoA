"""Unvalidated CPU-only outcome/cost models; never routes or calls a model API.

Each action has independent linear heads: BCE(sigmoid(w*x), reward), and
MSE(softplus(v*x), future_seconds / training_cost_mean). Both objectives add
(l2/2)*||coefficients||^2, excluding the intercept. Missing labels stay missing.
The external experiment, not an evidence_scope string, establishes randomization.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ACTIONS = ("NO_CANDIDATE", "D16_D9_CANDIDATE")
FORMAT = "fusion.progress_cost.linear.v1"


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite numeric value")
    return float(value)


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _softplus(z):
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


def _vector(features, names, means, scales):
    values = [features.get(name) for name in names]
    return ([1.0] + [0.0 if v is None else _number((_number(v) - mean) / scale)
            for v, mean, scale in zip(values, means, scales)]
            + [float(v is None) for v in values])


def _train(samples, dimension, *, cost, steps, learning_rate, l2):
    if not samples:
        return None
    weights = [0.0] * dimension
    for _ in range(steps):
        gradient = [0.0] * dimension
        for x, y in samples:
            z = math.fsum(w * value for w, value in zip(weights, x))
            error = (2.0 * (_softplus(z) - y) * _sigmoid(z)
                     if cost else _sigmoid(z) - y)
            for j, value in enumerate(x):
                gradient[j] += error * value / len(samples)
        weights = [_number(w - learning_rate * (g + (l2 * w if j else 0.0)))
                   for j, (w, g) in enumerate(zip(weights, gradient))]
    return weights


def fit(rows, feature_names, *, steps, learning_rate, l2):
    """Fit only caller-declared point-randomized, one-decision-per-attempt rows.

    Caller owns protocol validity and task/group-separated evaluation. No model
    is fitted at import; no observed batch is implicitly selected or exported.
    cost_complete=False excludes a cost lower bound, even when a number exists.
    """
    rows, names = list(rows), list(feature_names)
    if not rows or not names or len(set(names)) != len(names):
        raise ValueError("nonempty rows and unique feature names are required")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("feature names must be nonempty strings")
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    learning_rate, l2 = _number(learning_rate), _number(l2)
    if learning_rate <= 0 or l2 < 0:
        raise ValueError("learning_rate must be positive and l2 nonnegative")
    attempts, groups = set(), set()
    costs = []
    for row in rows:
        if row.get("evidence_scope") != "point_randomized":
            raise ValueError("whole-trial/observational rows are not point-randomized labels")
        attempt, group = row.get("attempt_id"), row.get("group_id")
        if not isinstance(attempt, str) or not attempt or attempt in attempts:
            raise ValueError("one nonempty unique attempt_id per training row is required")
        if not isinstance(group, str) or not group:
            raise ValueError("an explicit task-family/instance group_id is required")
        attempts.add(attempt)
        groups.add(group)
        if row.get("action") not in ACTIONS or not isinstance(row.get("features"), dict):
            raise ValueError("unsupported action or features")
        reward, seconds = row.get("reward"), row.get("future_agent_seconds")
        if reward is not None and _number(reward) not in (0.0, 1.0):
            raise ValueError("reward must be external binary feedback or None")
        if type(row.get("cost_complete")) is not bool:
            raise ValueError("cost_complete must be explicitly boolean")
        if seconds is not None and _number(seconds) < 0:
            raise ValueError("future cost cannot be negative")
        if row["cost_complete"] and seconds is not None:
            costs.append(float(seconds))
    means, scales, counts = [], [], []
    for name in names:
        observed = [_number(row["features"][name]) for row in rows
                    if row["features"].get(name) is not None]
        mean = math.fsum(observed) / len(observed) if observed else 0.0
        variance = math.fsum((v - mean)**2 for v in observed) / len(observed) if observed else 0.0
        means.append(_number(mean))
        scales.append(_number(math.sqrt(variance)) or 1.0)
        counts.append(len(observed))
    scale = (math.fsum(costs) / len(costs) if costs else 0.0) or 1.0
    vectors = [_vector(row["features"], names, means, scales) for row in rows]
    heads, support = {}, {}
    for action in ACTIONS:
        selected = [(row, x) for row, x in zip(rows, vectors) if row["action"] == action]
        outcomes = [(x, float(row["reward"])) for row, x in selected if row.get("reward") is not None]
        durations = [(x, float(row["future_agent_seconds"]) / scale) for row, x in selected
                     if row["cost_complete"] and row.get("future_agent_seconds") is not None]
        options = dict(steps=steps, learning_rate=learning_rate, l2=l2)
        heads[action] = {"success": _train(outcomes, len(vectors[0]), cost=False, **options),
                         "cost": _train(durations, len(vectors[0]), cost=True, **options)}
        support[action] = {"success": len(outcomes), "cost": len(durations)}
    if not any(n for counts_by_head in support.values() for n in counts_by_head.values()):
        raise ValueError("no observed outcome or complete cost labels")
    return {"format": FORMAT, "status": "fitted_unvalidated", "actions": list(ACTIONS),
            "feature_names": names, "means": means, "scales": scales,
            "feature_observed_counts": counts, "cost_scale_seconds": scale,
            "heads": heads, "support": support, "training_groups": sorted(groups),
            "evidence_scope": "caller_declared_point_randomized",
            "optimizer": {"steps": steps, "learning_rate": learning_rate, "l2": l2}}


def _check(model):
    if (model.get("format") != FORMAT or model.get("status") != "fitted_unvalidated"
            or model.get("actions") != list(ACTIONS)):
        raise ValueError("unsupported model artifact")
    names = model["feature_names"]
    if not names or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError("invalid feature names")
    for key in ("means", "scales", "feature_observed_counts"):
        if len(model[key]) != len(names):
            raise ValueError("preprocessing shape mismatch")
    for value in model["means"]:
        _number(value)
    if any(_number(v) <= 0 for v in model["scales"]) or _number(model["cost_scale_seconds"]) <= 0:
        raise ValueError("scales must be positive")
    for action in ACTIONS:
        for head in ("success", "cost"):
            weights, count = model["heads"][action][head], model["support"][action][head]
            if type(count) is not int or count < 0 or (weights is None) != (count == 0):
                raise ValueError("head support mismatch")
            if weights is not None:
                if len(weights) != 1 + 2 * len(names):
                    raise ValueError("coefficient shape mismatch")
                for value in weights:
                    _number(value)


def predict(model, features):
    """Return both estimates; no lambda, action choice, confidence gate or dispatch."""
    _check(model)
    x = _vector(features, model["feature_names"], model["means"], model["scales"])
    result = {}
    for action in ACTIONS:
        heads = model["heads"][action]
        success = heads["success"]
        cost = heads["cost"]
        result[action] = {
            "p_success": None if success is None else _sigmoid(math.fsum(w*v for w, v in zip(success, x))),
            "future_agent_seconds": None if cost is None else _number(
                model["cost_scale_seconds"] * _softplus(math.fsum(w*v for w, v in zip(cost, x)))),
            "training_support": dict(model["support"][action])}
    return {"status": model["status"], "actions": result,
            "note": "Unvalidated conditional estimates, not certified causal effects or a routing policy."}


def save(model, path):
    _check(model)
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def load(path):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    _check(model)
    return model
