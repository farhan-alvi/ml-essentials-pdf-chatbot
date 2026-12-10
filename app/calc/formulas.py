"""Calculation tools that implement the book's own formulas and models in Python.

The LLM decides WHICH tool to call and with WHICH numbers (it reads them from the
question and the retrieved book text). Python does the arithmetic and writes out the
working step by step, so numbers in answers are always exact and traceable.

Every tool returns:
    {"result": ..., "working": "step-by-step text", "source": {section, page, type, label}}
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass
from typing import Any, Callable


class CalcError(ValueError):
    """Bad input for a calculation (shown to the LLM so it can correct itself)."""


def fmt(x: float, digits: int = 4) -> str:
    """Format a number the way a person would write it (no 0.30000000000000004)."""
    if isinstance(x, bool):
        return str(x)
    if float(x).is_integer() and abs(x) < 1e15:
        return f"{int(x):,}".replace(",", " ") if abs(x) >= 10000 else str(int(x))
    return f"{x:.{digits}g}" if abs(x) < 1e-3 or abs(x) >= 1e6 else f"{round(x, digits):g}"


def _num(value: Any, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise CalcError(f"'{name}' must be a number, got {value!r}")
    if math.isnan(v) or math.isinf(v):
        raise CalcError(f"'{name}' must be a finite number")
    return v


def _nums(values: Any, name: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or not values:
        raise CalcError(f"'{name}' must be a non-empty list of numbers")
    return [_num(v, f"{name}[{i}]") for i, v in enumerate(values)]


def _src(section: str, page: int, kind: str, label: str = "") -> dict:
    return {"section": section, "page": page, "type": kind, "label": label}


# ----------------------------------------------------------------------------
# The book's models and formulas
# ----------------------------------------------------------------------------
def house_price_model(area_m2: float, age_years: float) -> dict:
    """Worked example 'Reading a fitted model' (section 3.2, PDF p.16):
    price ($1000) = 40 + 2.1 x area - 1.5 x age."""
    area, age = _num(area_m2, "area_m2"), _num(age_years, "age_years")
    if area < 0 or age < 0:
        raise CalcError("area and age cannot be negative")
    a, b = 2.1 * area, 1.5 * age
    price = 40 + a - b
    working = (
        f"Book model (p.16): price = 40 + 2.1 × area − 1.5 × age (in thousands of dollars)\n"
        f"= 40 + 2.1 × {fmt(area)} − 1.5 × {fmt(age)}\n"
        f"= 40 + {fmt(a)} − {fmt(b)}\n"
        f"= {fmt(price)} thousand dollars = ${price * 1000:,.0f}"
    )
    return {"result": round(price * 1000, 2), "unit": "dollars", "working": working,
            "source": _src("3.2 Fitting by Least Squares", 16, "text")}


def linear_model_prediction(intercept: float, weights: list, features: list, feature_names: list | None = None) -> dict:
    """Linear regression (Equation 3.1.1, p.15): prediction = intercept + sum(weight x feature)."""
    b = _num(intercept, "intercept")
    w, x = _nums(weights, "weights"), _nums(features, "features")
    if len(w) != len(x):
        raise CalcError(f"{len(w)} weights but {len(x)} features - they must match")
    names = feature_names if feature_names and len(feature_names) == len(x) else [f"x{i + 1}" for i in range(len(x))]
    products = [wi * xi for wi, xi in zip(w, x)]
    total = b + sum(products)
    terms = " + ".join(f"{fmt(wi)} × {fmt(xi)}" for wi, xi in zip(w, x))
    working = (
        f"Linear model (Equation 3.1.1): prediction = intercept + Σ weight × feature\n"
        f"= {fmt(b)} + {terms}\n"
        f"= {fmt(b)} + " + " + ".join(fmt(p) for p in products) + f"\n= {fmt(total)}"
        + f"\n(features: {', '.join(str(n) for n in names)})"
    )
    return {"result": round(total, 6), "working": working,
            "source": _src("3.1 The Linear Model", 15, "formula", "Equation (3.1.1)")}


def sigmoid(z: float) -> dict:
    """Sigmoid function (Equation 4.1.1, p.20): sigmoid(z) = 1 / (1 + e^(-z))."""
    zz = _num(z, "z")
    e = math.exp(-zz)
    p = 1 / (1 + e)
    working = (
        f"sigmoid(z) = 1 / (1 + e^(−z))  (Equation 4.1.1)\n"
        f"= 1 / (1 + e^(−{fmt(zz)})) = 1 / (1 + {fmt(e)}) = {fmt(p)}"
    )
    return {"result": round(p, 6), "working": working,
            "source": _src("4.1 Logistic Regression", 20, "formula", "Equation (4.1.1)")}


def logistic_regression_probability(intercept: float, weights: list, features: list) -> dict:
    """Logistic regression (Definition 4.1.1, p.20): weighted sum, then the sigmoid."""
    b = _num(intercept, "intercept")
    w, x = _nums(weights, "weights"), _nums(features, "features")
    if len(w) != len(x):
        raise CalcError(f"{len(w)} weights but {len(x)} features - they must match")
    z = b + sum(wi * xi for wi, xi in zip(w, x))
    p = 1 / (1 + math.exp(-z))
    terms = " + ".join(f"{fmt(wi)} × {fmt(xi)}" for wi, xi in zip(w, x))
    working = (
        f"Score z = {fmt(b)} + {terms} = {fmt(z)}\n"
        f"Probability = sigmoid(z) = 1 / (1 + e^(−{fmt(z)})) = {fmt(p)}\n"
        f"With the default threshold of 0.5 the prediction is the {'positive' if p >= 0.5 else 'negative'} class."
    )
    return {"result": round(p, 6), "working": working,
            "source": _src("4.1 Logistic Regression", 20, "formula", "Equation (4.1.1)")}


def bayes_posterior(prior: float, true_positive_rate: float, false_positive_rate: float, population: float = 10000) -> dict:
    """Bayes' theorem (Equation 2.2.1, p.11), set out with counts like the book's medical-test example."""
    p = _num(prior, "prior")
    tpr, fpr = _num(true_positive_rate, "true_positive_rate"), _num(false_positive_rate, "false_positive_rate")
    n = _num(population, "population")
    for name, v in (("prior", p), ("true_positive_rate", tpr), ("false_positive_rate", fpr)):
        if not 0 <= v <= 1:
            raise CalcError(f"{name} must be a probability between 0 and 1 (e.g. 0.01 for 1%)")
    ill = n * p
    healthy = n - ill
    true_pos = ill * tpr
    false_pos = healthy * fpr
    positives = true_pos + false_pos
    if positives == 0:
        raise CalcError("no positive test results, the posterior is undefined")
    post = true_pos / positives
    working = (
        f"Bayes' theorem (Equation 2.2.1): P(condition | positive) = P(positive | condition) × P(condition) / P(positive)\n"
        f"Out of {fmt(n)} people: {fmt(ill)} have the condition ({fmt(p * 100)}%), {fmt(healthy)} do not.\n"
        f"True positives = {fmt(ill)} × {fmt(tpr)} = {fmt(true_pos)}\n"
        f"False positives = {fmt(healthy)} × {fmt(fpr)} = {fmt(false_pos)}\n"
        f"P(condition | positive) = {fmt(true_pos)} / ({fmt(true_pos)} + {fmt(false_pos)}) = {fmt(post)} ≈ {post * 100:.1f}%"
    )
    return {"result": round(post, 6), "working": working,
            "source": _src("2.2 Probability and Uncertainty", 11, "formula", "Equation (2.2.1)")}


def gradient_descent_step(old_weights: list, learning_rate: float, gradient: list) -> dict:
    """Gradient descent update (Equation 2.3.1, p.13): new = old - learning rate x gradient."""
    w, g = _nums(old_weights, "old_weights"), _nums(gradient, "gradient")
    lr = _num(learning_rate, "learning_rate")
    if len(w) != len(g):
        raise CalcError("old_weights and gradient must have the same length")
    new = [wi - lr * gi for wi, gi in zip(w, g)]
    lines = [f"new weight = old weight − learning rate × gradient  (Equation 2.3.1)"]
    for i, (wi, gi, ni) in enumerate(zip(w, g, new)):
        lines.append(f"w{i + 1}: {fmt(wi)} − {fmt(lr)} × {fmt(gi)} = {fmt(wi)} − {fmt(lr * gi)} = {fmt(ni)}")
    return {"result": [round(v, 6) for v in new], "working": "\n".join(lines),
            "source": _src("2.3 Optimisation", 13, "formula", "Equation (2.3.1)")}


def classification_metrics(true_positives: float, false_positives: float, false_negatives: float,
                           true_negatives: float | None = None) -> dict:
    """Accuracy, precision, recall, specificity and F1 (Table 5.3.2, p.26)."""
    tp, fp, fn = (_num(true_positives, "true_positives"), _num(false_positives, "false_positives"),
                  _num(false_negatives, "false_negatives"))
    tn = None if true_negatives is None else _num(true_negatives, "true_negatives")
    if min(tp, fp, fn, tn or 0) < 0:
        raise CalcError("counts cannot be negative")
    res: dict[str, float] = {}
    lines = [f"Counts: TP = {fmt(tp)}, FP = {fmt(fp)}, FN = {fmt(fn)}" + (f", TN = {fmt(tn)}" if tn is not None else "")]
    if tp + fp > 0:
        res["precision"] = tp / (tp + fp)
        lines.append(f"Precision = TP / (TP + FP) = {fmt(tp)} / {fmt(tp + fp)} = {fmt(res['precision'])} ({res['precision'] * 100:.1f}%)")
    if tp + fn > 0:
        res["recall"] = tp / (tp + fn)
        lines.append(f"Recall = TP / (TP + FN) = {fmt(tp)} / {fmt(tp + fn)} = {fmt(res['recall'])} ({res['recall'] * 100:.1f}%)")
    if "precision" in res and "recall" in res and res["precision"] + res["recall"] > 0:
        pr, rc = res["precision"], res["recall"]
        res["f1"] = 2 * pr * rc / (pr + rc)
        lines.append(f"F1 = 2 × P × R / (P + R) = 2 × {fmt(pr)} × {fmt(rc)} / ({fmt(pr)} + {fmt(rc)}) = {fmt(res['f1'])} ({res['f1'] * 100:.1f}%)")
    if tn is not None:
        total = tp + fp + fn + tn
        if total > 0:
            res["accuracy"] = (tp + tn) / total
            lines.append(f"Accuracy = (TP + TN) / all = {fmt(tp + tn)} / {fmt(total)} = {fmt(res['accuracy'])} ({res['accuracy'] * 100:.1f}%)")
        if tn + fp > 0:
            res["specificity"] = tn / (tn + fp)
            lines.append(f"Specificity = TN / (TN + FP) = {fmt(tn)} / {fmt(tn + fp)} = {fmt(res['specificity'])} ({res['specificity'] * 100:.1f}%)")
    return {"result": {k: round(v, 6) for k, v in res.items()}, "working": "\n".join(lines),
            "source": _src("5.3 Measuring Classification Performance", 26, "table", "Table 5.3.2")}


def softmax(scores: list, class_names: list | None = None) -> dict:
    """Softmax function (section 4.3, p.21-22): turns class scores into probabilities."""
    s = _nums(scores, "scores")
    names = class_names if class_names and len(class_names) == len(s) else [f"class {i + 1}" for i in range(len(s))]
    m = max(s)
    exps = [math.exp(v - m) for v in s]
    total = sum(exps)
    probs = [e / total for e in exps]
    lines = ["softmax: probability of class i = e^(score i) / Σ e^(score j)"]
    lines.append("e^(score): " + ", ".join(f"{n}: e^{fmt(v)} = {fmt(math.exp(v))}" for n, v in zip(names, s)))
    lines.append(f"sum = {fmt(sum(math.exp(v) for v in s))}")
    lines.append("probabilities: " + ", ".join(f"{n} = {p * 100:.1f}%" for n, p in zip(names, probs)))
    return {"result": {str(n): round(p, 6) for n, p in zip(names, probs)}, "working": "\n".join(lines),
            "source": _src("4.3 More Than Two Classes", 22, "text")}


def odds_multiplier(weight: float, change_in_feature: float = 1) -> dict:
    """Logistic regression weights act on the log-odds (p.20-21): a change of d in a feature
    multiplies the odds by e^(weight x d)."""
    w, d = _num(weight, "weight"), _num(change_in_feature, "change_in_feature")
    m = math.exp(w * d)
    working = (
        f"Adding {fmt(w * d)} to the log-odds multiplies the odds by e^({fmt(w)} × {fmt(d)}) = e^{fmt(w * d)} = {fmt(m)}"
    )
    return {"result": round(m, 6), "working": working,
            "source": _src("4.2 Training a Classifier", 21, "text")}


def mlp_parameter_count(layer_sizes: list) -> dict:
    """Weights + biases of a fully connected network (Figure 8.1.1, p.39: 3-4-4-2 has 46)."""
    sizes = [int(v) for v in _nums(layer_sizes, "layer_sizes")]
    if len(sizes) < 2 or min(sizes) < 1:
        raise CalcError("give at least two layer sizes, each at least 1 (input first, output last)")
    weights = [a * b for a, b in zip(sizes, sizes[1:])]
    biases = sizes[1:]
    total = sum(weights) + sum(biases)
    working = (
        f"Layers {' - '.join(map(str, sizes))}\n"
        f"Weights = " + " + ".join(f"{a}×{b}" for a, b in zip(sizes, sizes[1:])) + f" = {' + '.join(map(str, weights))} = {sum(weights)}\n"
        f"Biases (one per non-input unit) = {' + '.join(map(str, biases))} = {sum(biases)}\n"
        f"Total parameters = {sum(weights)} + {sum(biases)} = {total}"
    )
    return {"result": total, "working": working,
            "source": _src("8.1 From Neurons to Networks", 39, "figure", "Figure 8.1.1")}


def regression_errors(actual: list, predicted: list) -> dict:
    """Residuals, MSE, RMSE and MAE (sections 3.2 and 3.6, p.15 and p.18)."""
    y, yhat = _nums(actual, "actual"), _nums(predicted, "predicted")
    if len(y) != len(yhat):
        raise CalcError("actual and predicted must have the same length")
    res = [a - p for a, p in zip(y, yhat)]
    mse = sum(r * r for r in res) / len(res)
    mae = sum(abs(r) for r in res) / len(res)
    rmse = math.sqrt(mse)
    working = (
        f"Residuals (true − predicted): {', '.join(fmt(r) for r in res)}\n"
        f"MSE = mean of squared residuals = {fmt(mse)}\n"
        f"RMSE = √MSE = {fmt(rmse)}\n"
        f"MAE = mean of |residual| = {fmt(mae)}"
    )
    return {"result": {"residuals": [round(r, 6) for r in res], "mse": round(mse, 6), "rmse": round(rmse, 6),
                       "mae": round(mae, 6)}, "working": working,
            "source": _src("3.6 Measuring Regression Quality", 18, "text")}


def impurity_two_class(p: float) -> dict:
    """Entropy, Gini index and misclassification for a two-class group (section 7.1, Figure 7.1.2)."""
    q = _num(p, "p")
    if not 0 <= q <= 1:
        raise CalcError("p is a proportion between 0 and 1")
    ent = -sum(v * math.log2(v) for v in (q, 1 - q) if v > 0)
    gini = 1 - q * q - (1 - q) ** 2
    mis = min(q, 1 - q)
    working = (
        f"Proportion of class 1: p = {fmt(q)}, class 0: {fmt(1 - q)}\n"
        f"Entropy = −p·log2(p) − (1−p)·log2(1−p) = {fmt(ent)} bits\n"
        f"Gini = 1 − p² − (1−p)² = {fmt(gini)} (probability that two random examples differ)\n"
        f"Misclassification = min(p, 1−p) = {fmt(mis)}"
    )
    return {"result": {"entropy_bits": round(ent, 6), "gini": round(gini, 6), "misclassification": round(mis, 6)},
            "working": working, "source": _src("7.1 Decision Trees", 34, "figure", "Figure 7.1.2")}


_OPS: dict[type, Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod,
}
_FUNCS: dict[str, Callable] = {"exp": math.exp, "log": math.log, "log2": math.log2, "sqrt": math.sqrt, "abs": abs}


def evaluate_expression(expression: str, description: str = "") -> dict:
    """Safe arithmetic for any other calculation that uses numbers from the book
    (only + - * / ** % and exp/log/log2/sqrt/abs; no variables, no code)."""
    expr = str(expression).replace("×", "*").replace("−", "-").replace("^", "**")

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise CalcError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and len(node.args) == 1:
            return _FUNCS[node.func.id](ev(node.args[0]))
        raise CalcError("only numbers, + - * / ** % and exp/log/log2/sqrt/abs are allowed")

    try:
        value = ev(ast.parse(expr, mode="eval"))
    except CalcError:
        raise
    except ZeroDivisionError:
        raise CalcError("division by zero")
    except Exception as exc:
        raise CalcError(f"could not evaluate '{expression}': {exc}")
    working = (f"{description}: " if description else "") + f"{expression} = {fmt(value)}"
    return {"result": round(value, 6), "working": working, "source": None}


# ----------------------------------------------------------------------------
# Registry with JSON schemas (used for LLM function calling)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Tool:
    name: str
    func: Callable[..., dict]
    description: str
    parameters: dict


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


NUM = {"type": "number"}
NUM_LIST = {"type": "array", "items": {"type": "number"}}
STR_LIST = {"type": "array", "items": {"type": "string"}}

TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("house_price_model", house_price_model,
         "The book's fitted house-price model (worked example, p.16): price in $1000 = 40 + 2.1*area_m2 - 1.5*age_years. "
         "Use for any house-price prediction from area and age.",
         _obj({"area_m2": NUM, "age_years": NUM}, ["area_m2", "age_years"])),
    Tool("linear_model_prediction", linear_model_prediction,
         "Prediction of any linear regression model: intercept + sum(weight*feature) (Equation 3.1.1).",
         _obj({"intercept": NUM, "weights": NUM_LIST, "features": NUM_LIST, "feature_names": STR_LIST},
              ["intercept", "weights", "features"])),
    Tool("sigmoid", sigmoid, "Sigmoid function 1/(1+e^-z) (Equation 4.1.1).", _obj({"z": NUM}, ["z"])),
    Tool("logistic_regression_probability", logistic_regression_probability,
         "Probability of the positive class from a logistic regression: sigmoid(intercept + sum(weight*feature)).",
         _obj({"intercept": NUM, "weights": NUM_LIST, "features": NUM_LIST}, ["intercept", "weights", "features"])),
    Tool("bayes_posterior", bayes_posterior,
         "Bayes' theorem (Equation 2.2.1) for a test: probability of the condition given a positive result. "
         "prior = base rate (0.01 for 1%), true_positive_rate = detection rate, false_positive_rate = false alarm rate.",
         _obj({"prior": NUM, "true_positive_rate": NUM, "false_positive_rate": NUM, "population": NUM},
              ["prior", "true_positive_rate", "false_positive_rate"])),
    Tool("gradient_descent_step", gradient_descent_step,
         "One gradient descent update (Equation 2.3.1): new weights = old weights - learning rate * gradient.",
         _obj({"old_weights": NUM_LIST, "learning_rate": NUM, "gradient": NUM_LIST},
              ["old_weights", "learning_rate", "gradient"])),
    Tool("classification_metrics", classification_metrics,
         "Precision, recall, F1, accuracy and specificity from confusion-matrix counts (Table 5.3.2). "
         "true_negatives is optional (needed for accuracy/specificity).",
         _obj({"true_positives": NUM, "false_positives": NUM, "false_negatives": NUM, "true_negatives": NUM},
              ["true_positives", "false_positives", "false_negatives"])),
    Tool("softmax", softmax, "Softmax: converts a list of class scores into probabilities that sum to one.",
         _obj({"scores": NUM_LIST, "class_names": STR_LIST}, ["scores"])),
    Tool("odds_multiplier", odds_multiplier,
         "How much a logistic-regression weight multiplies the odds: e^(weight * change_in_feature).",
         _obj({"weight": NUM, "change_in_feature": NUM}, ["weight"])),
    Tool("mlp_parameter_count", mlp_parameter_count,
         "Number of weights and biases in a fully connected network, given layer sizes from input to output.",
         _obj({"layer_sizes": NUM_LIST}, ["layer_sizes"])),
    Tool("regression_errors", regression_errors, "Residuals, MSE, RMSE and MAE from true and predicted values.",
         _obj({"actual": NUM_LIST, "predicted": NUM_LIST}, ["actual", "predicted"])),
    Tool("impurity_two_class", impurity_two_class,
         "Entropy (bits), Gini index and misclassification rate for a two-class group with class-1 proportion p.",
         _obj({"p": NUM}, ["p"])),
    Tool("evaluate_expression", evaluate_expression,
         "Safe calculator for any other arithmetic with numbers from the book or question, e.g. '(95/590)*100'. "
         "Allowed: numbers, + - * / ** %, exp(), log(), log2(), sqrt(), abs().",
         _obj({"expression": {"type": "string"}, "description": {"type": "string"}}, ["expression"])),
]}


def run_tool(name: str, args: dict) -> dict:
    """Run a tool by name. Errors come back as {'error': ...} so the LLM can recover."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool '{name}'"}
    try:
        out = tool.func(**(args or {}))
        if isinstance(out, dict) and out.get("working"):
            # the last line holds the rounded result; the LLM is told to quote it as is
            out["final_line"] = out["working"].strip().splitlines()[-1]
        return out
    except CalcError as exc:
        return {"error": str(exc)}
    except TypeError as exc:  # wrong / missing argument names
        return {"error": f"bad arguments for {name}: {exc}"}
