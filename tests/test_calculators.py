"""The calculators must reproduce the numbers printed in the book."""

import pytest

from app.calc.formulas import TOOLS, run_tool


def test_house_price_matches_book_examples():
    assert run_tool("house_price_model", {"area_m2": 100, "age_years": 20})["result"] == 220000  # p.16
    out = run_tool("house_price_model", {"area_m2": 70, "age_years": 5})                       # Mr. X
    assert out["result"] == 179500
    assert "40 + 2.1 × 70 − 1.5 × 5" in out["working"] and "$179,500" in out["working"]
    assert out["source"]["page"] == 16


def test_bayes_medical_test():  # p.11: 95 of 590 positives, about 16%
    out = run_tool("bayes_posterior", {"prior": 0.01, "true_positive_rate": 0.95, "false_positive_rate": 0.05})
    assert out["result"] == pytest.approx(95 / 590, abs=1e-6)
    assert "495" in out["working"]


def test_fraud_metrics():  # p.26: accuracy 99.4%, precision 67%, recall 80%, F1 about 73%
    r = run_tool("classification_metrics", {"true_positives": 80, "false_positives": 40,
                                            "false_negatives": 20, "true_negatives": 9860})["result"]
    assert r["accuracy"] == pytest.approx(0.994)
    assert round(r["precision"], 2) == 0.67 and r["recall"] == 0.8 and round(r["f1"], 2) == 0.73


def test_softmax_cat_dog_rabbit():  # p.22: about 66%, 24%, 10%
    r = run_tool("softmax", {"scores": [2.0, 1.0, 0.1], "class_names": ["cat", "dog", "rabbit"]})["result"]
    assert [round(r[k], 2) for k in ("cat", "dog", "rabbit")] == [0.66, 0.24, 0.10]


def test_network_parameters():  # Figure 8.1.1: 46
    assert run_tool("mlp_parameter_count", {"layer_sizes": [3, 4, 4, 2]})["result"] == 46


def test_odds_and_sigmoid():
    assert round(run_tool("odds_multiplier", {"weight": 0.4})["result"], 1) == 1.5  # p.21
    assert run_tool("sigmoid", {"z": 0})["result"] == 0.5


def test_gradient_descent_step():
    out = run_tool("gradient_descent_step", {"old_weights": [1.0, 2.0], "learning_rate": 0.1, "gradient": [4.0, -2.0]})
    assert out["result"] == [0.6, 2.2]


def test_bad_input_returns_error_not_exception():
    assert "error" in run_tool("house_price_model", {"area_m2": "big", "age_years": 5})
    assert "error" in run_tool("house_price_model", {"area": 70})
    assert "error" in run_tool("bayes_posterior", {"prior": 5, "true_positive_rate": 0.9, "false_positive_rate": 0.1})
    assert "error" in run_tool("no_such_tool", {})


def test_expression_evaluator_is_safe():
    assert run_tool("evaluate_expression", {"expression": "(95 / 590) * 100"})["result"] == pytest.approx(16.101695, abs=1e-5)
    for evil in ["__import__('os').system('dir')", "open('x')", "2 ** 10000", "1/0"]:
        assert "error" in run_tool("evaluate_expression", {"expression": evil})


def test_every_tool_has_a_schema():
    for tool in TOOLS.values():
        assert tool.parameters["type"] == "object" and tool.description
