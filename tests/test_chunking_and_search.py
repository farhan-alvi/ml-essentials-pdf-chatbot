"""Chunks never cut tables/figures/formulas/worked examples, and search finds the right ones."""

import pytest

from app.ingest.chunker import MAX_CHARS


def test_each_table_figure_formula_is_one_whole_chunk(elements, chunks):
    for e in elements:
        if e.kind in ("table", "figure", "formula") or e.role == "worked_example":
            holders = [c for c in chunks if e.text in c.text]
            assert len(holders) == 1, e.label or e.text[:40]
            if e.kind in ("table", "figure", "formula"):
                assert holders[0].kind == e.kind and holders[0].label == e.label


def test_text_chunks_respect_size_and_section(chunks):
    for c in chunks:
        if c.kind == "text" and c.role == "paragraph":
            # a single long paragraph may exceed the target, merged ones may not by much
            assert len(c.text) < MAX_CHARS * 1.5, c.id
        assert c.page >= 1 and c.section


@pytest.mark.parametrize("question, expected_label, expected_page", [
    ("Which algorithms are slow to scale to big data?", "Table A.1.1", 47),
    ("Loan tree: income above 40k, debt ratio 0.5. Approve?", "Figure 7.1.1", 33),
    ("Does ridge regression set weights to exactly zero?", "Table 3.5.1", 18),
    ("How many parameters does the network in Figure 8.1.1 have?", "Figure 8.1.1", 39),
    ("What is the formula for the sigmoid function?", "Equation (4.1.1)", 20),
])
def test_search_finds_the_right_item(index, question, expected_label, expected_page):
    hits = index.search(question, k=8)
    labels = [(h.chunk.label, h.chunk.page) for h in hits[:3]]
    assert (expected_label, expected_page) in labels


def test_search_finds_worked_example_for_house_price(index):
    hits = index.search("House-price model: 70 m2, 5 years old. Price?", k=3)
    assert any("Reading a fitted model" in h.chunk.text for h in hits)


def test_off_topic_question_has_low_similarity(index):
    hits = index.search("What is the capital of France?", k=8)
    assert max(h.vector_score for h in hits) < 0.5
