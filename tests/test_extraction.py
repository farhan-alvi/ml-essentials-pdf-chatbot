"""The extraction must find every table, figure and numbered formula with the right
number, section and page, and keep table rows/columns intact."""

import pymupdf
import pytest

from app.ingest.extract import BookExtractor, PDFReadError, clean_table, join_fragments

EXPECTED_TABLES = {
    "Table 1.2.1": 6, "Table 1.3.1": 7, "Table 2.3.1": 13, "Table 3.5.1": 18, "Table 4.4.1": 22,
    "Table 5.3.1": 25, "Table 5.3.2": 26, "Table 5.5.1": 28, "Table 6.1.1": 30, "Table 6.2.1": 31,
    "Table 7.2.1": 35, "Table 7.3.1": 36, "Table 8.2.1": 40, "Table 9.3.1": 46, "Table A.1.1": 47,
}
EXPECTED_FIGURES = {
    "Figure 1.5.1": 8, "Figure 2.2.1": 12, "Figure 2.3.1": 13, "Figure 3.2.1": 16, "Figure 3.3.1": 17,
    "Figure 3.4.1": 18, "Figure 4.1.1": 21, "Figure 5.2.1": 25, "Figure 5.3.1": 27, "Figure 5.5.1": 27,
    "Figure 6.1.1": 29, "Figure 7.1.1": 33, "Figure 7.1.2": 34, "Figure 7.3.1": 36, "Figure 8.1.1": 39,
    "Figure 8.2.1": 39, "Figure 9.1.1": 43, "Figure 9.3.1": 45,
}


def by_label(elements):
    return {e.label: e for e in elements if e.label}


def test_all_15_tables_found_on_right_pages(elements):
    tables = {e.label: e.page for e in elements if e.kind == "table"}
    assert tables == EXPECTED_TABLES


def test_all_18_figures_found_on_right_pages(elements):
    figures = {e.label: e.page for e in elements if e.kind == "figure"}
    assert figures == EXPECTED_FIGURES


def test_every_figure_has_description_and_image(elements):
    for e in elements:
        if e.kind == "figure":
            assert len(e.description) > 100, e.label
            assert e.image.endswith(".png")


def test_sections_come_from_label_number(elements):
    labels = by_label(elements)
    assert labels["Figure 7.1.1"].section == "7.1 Decision Trees"
    assert labels["Figure 3.4.1"].section.startswith("3.4 ")  # floats onto a 3.5 page
    assert labels["Table A.1.1"].section == "A.1 Algorithm Selection Guide"


def test_table_a11_rows_and_columns_intact(elements):
    rows = by_label(elements)["Table A.1.1"].rows
    assert rows[0] == ["Algorithm", "Interpretability", "Needs scaling", "Scales to big data", "Best suited for"]
    as_dict = {r[0]: r for r in rows[1:]}
    assert len(as_dict) == 8
    assert as_dict["k-nearest neighbours"][3] == "slow"
    assert as_dict["Kernel SVM"][3] == "slow"
    assert as_dict["Linear / logistic regression"][4] == "baselines, explanation, many sparse features"
    assert "Naïve Bayes" in as_dict  # unmapped character repaired


def test_table_351_ridge_vs_lasso(elements):
    rows = by_label(elements)["Table 3.5.1"].rows
    zero = next(r for r in rows if r[0] == "Sets weights exactly to zero")
    assert zero[1:] == ["no", "no", "yes"]  # OLS, ridge, lasso


def test_confusion_matrix_multirow_split(elements):
    rows = by_label(elements)["Table 5.3.1"].rows
    assert rows[0][2:] == ["Predicted Positive", "Predicted Negative"]
    assert rows[1] == ["Actual", "Positive", "True positive (TP)", "False negative (FN)"]
    assert rows[2] == ["Actual", "Negative", "False positive (FP)", "True negative (TN)"]


def test_formulas_linearised(elements):
    formulas = {e.label: e.text for e in elements if e.kind == "formula"}
    assert set(formulas) == {"Equation (2.2.1)", "Equation (2.3.1)", "Equation (3.1.1)", "Equation (4.1.1)"}
    assert "sigmoid(z) = (1) / (1 + e^(−z))" in formulas["Equation (4.1.1)"]
    assert "(P(evidence | hypothesis) × P(hypothesis)) / (P(evidence))" in formulas["Equation (2.2.1)"]


def test_worked_examples_kept_whole(elements):
    worked = [e for e in elements if e.role == "worked_example"]
    assert len(worked) == 10  # medical test, house price, credit, softmax, fraud, customer, spam, training step, segments, images
    house = next(e for e in worked if "Reading a fitted model" in e.text)
    assert "40 + 210" in house.text and "residual is +15" in house.text and house.page == 16


def test_table_of_contents_skipped(elements):
    assert not any(". . . . ." in e.text for e in elements)


def test_hyphen_joining():
    vocab = {"regression", "high", "dimensional", "long", "term"}
    assert join_fragments("logistic re-", "gression", vocab) == "logistic regression"
    assert join_fragments("high-", "dimensional data", vocab) == "high-dimensional data"


def test_clean_table_merges_wrapped_rows():
    raw = [["Name", "Col"], ["Radial basis func-", "x"], ["tion", ""], ["Other", "y"], ["", "more"]]
    assert clean_table(raw, {"function"}) == [["Name", "Col"], ["Radial basis function", "x"], ["Other", "y more"]]


def test_unreadable_files_raise_clear_error(tmp_path):
    missing = tmp_path / "missing.pdf"
    with pytest.raises(PDFReadError, match="not found"):
        BookExtractor(missing, tmp_path)
    broken = tmp_path / "broken.pdf"
    broken.write_text("not a pdf")
    with pytest.raises(PDFReadError, match="damaged or is not a PDF"):
        BookExtractor(broken, tmp_path)
    empty = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(empty)
    with pytest.raises(PDFReadError, match="no extractable text"):
        BookExtractor(empty, tmp_path)
