"""Step 1 of the pipeline: read the PDF and turn every page into structured *elements*.

An element is one meaningful, self-contained piece of the book:

* ``text``    - a paragraph, or a whole shaded box (definition, worked example, key idea...)
* ``formula`` - a text element that contains a numbered equation such as (4.1.1)
* ``table``   - a table with its rows and columns kept intact
* ``figure``  - a figure: caption + the words drawn inside it + a stored description

Every element knows its page (1-48), its section (e.g. "7.1 Decision Trees") and, for
tables/figures/formulas, its label (e.g. "Table 3.5.1").

Only PyMuPDF is used. The book is a single-column LaTeX document, which allows a few
simple, explainable rules (font size for headings, shaded rectangles for boxes,
"Figure X.Y.Z." captions under figures, "Table X.Y.Z." captions above tables).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# Layout constants measured on Machine_Learning_Essentials.pdf (see README)
# ----------------------------------------------------------------------------
HEADER_BOTTOM = 40.0          # running head ("2.3 OPTIMISATION   9") lives above this y
FOOTER_TOP = 675.0            # page number lives below this y
BODY_FONT_MIN = 9.5           # body text is ~10pt; text drawn inside figures is <= 9pt
SECTION_FONT = (13.0, 16.0)   # "7.1 Decision Trees" headings are 14.35pt
CHAPTER_FONT_MIN = 20.0       # chapter titles are ~24.8pt, chapter numbers ~60pt
WHITE = (1.0, 1.0, 1.0)

FIG_CAPTION_RE = re.compile(r"^Figure\s+([A-Z0-9]+\.\d+\.\d+)\.")
TAB_CAPTION_RE = re.compile(r"^Table\s+([A-Z0-9]+\.\d+\.\d+)\.")
EQ_NUMBER_RE = re.compile(r"\((\d+\.\d+\.\d+)\)\s*$")
SECTION_RE = re.compile(r"^([A-Z]|\d+)\.(\d+)\s+(.+)$")


class PDFReadError(RuntimeError):
    """Raised when the PDF cannot be opened or contains no readable text."""


@dataclass
class Element:
    kind: str                     # text | formula | table | figure
    page: int                     # 1-based PDF page where the element starts
    section: str                  # e.g. "3.5 Regularisation"
    text: str                     # plain text of the element (what gets embedded)
    label: str = ""               # "Table 3.5.1", "Figure 7.1.1", "Equation (2.3.1)"
    caption: str = ""             # caption for tables/figures
    role: str = "paragraph"       # paragraph | definition | worked_example | key_idea | summary | exercises
    rows: list[list[str]] | None = None   # tables only: header row first
    figure_text: str = ""         # figures only: words drawn inside the figure
    description: str = ""         # figures only: stored (vision) description
    image: str = ""               # figures only: rendered PNG file name
    y0: float = 0.0               # vertical position, used only for ordering

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Block:
    """A PyMuPDF text block plus the font facts we need for classification."""

    number: int
    rect: pymupdf.Rect
    text: str
    max_size: float
    first_bold: bool
    lines: list[tuple[pymupdf.Rect, str]] = field(default_factory=list)

    @property
    def cy(self) -> float:
        return (self.rect.y0 + self.rect.y1) / 2


@dataclass
class _Unit:
    """A run of text that belongs together (one paragraph or one shaded box)."""

    page: int
    section: str
    y0: float
    parts: list[str] = field(default_factory=list)
    role: str = "paragraph"
    equations: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------
# Small text helpers
# ----------------------------------------------------------------------------
def build_vocabulary(doc: pymupdf.Document) -> set[str]:
    """All words of the book, used to decide how to rejoin hyphenated words.

    Fragments created by line-end hyphenation ("con-" / "trastive") are left out, so
    they are not mistaken for real words.
    """
    word = r"[A-Za-zÀ-ÿ]+"
    standalone: set[str] = set()
    joined: list[tuple[str, str]] = []
    for page in doc:
        text = page.get_text()
        joined += re.findall(rf"({word})-\n({word})", text)
        cleaned = re.sub(rf"{word}-\n{word}", " ", text)
        standalone.update(w.lower() for w in re.findall(word, cleaned))
    vocab = set(standalone)
    for left, right in joined:
        if left.lower() not in standalone:  # "regres-" + "sion" -> "regression"
            vocab.add((left + right).lower())
    return vocab


def join_fragments(a: str, b: str, vocab: set[str]) -> str:
    """Join two pieces of text that were split across lines.

    LaTeX hyphenates long words ("regres-" + "sion"). We remove the hyphen when the
    joined word exists elsewhere in the book, keep it when the first part is a real
    word on its own ("high-" + "dimensional"), and remove it otherwise.
    """
    a, b = a.rstrip(), b.strip()
    if not a:
        return b
    if not b:
        return a
    if a.endswith(("–", "—")):
        return a + b
    if a.endswith("-"):
        head = re.findall(r"[A-Za-zÀ-ÿ]+$", a[:-1])
        tail = re.match(r"[A-Za-zÀ-ÿ]+", b)
        left = head[-1] if head else ""
        right = tail.group(0) if tail else ""
        if (left + right).lower() in vocab:
            return a[:-1] + b
        if len(left) > 2 and left.lower() in vocab:
            return a + b
        return a[:-1] + b
    return a + " " + b


def join_lines(text: str, vocab: set[str]) -> str:
    out = ""
    for line in text.splitlines():
        out = join_fragments(out, line, vocab)
    return re.sub(r"[ \t]+", " ", out).strip()


def fix_replacement_chars(text: str, vocab: set[str]) -> str:
    """Repair characters the PDF font could not map (e.g. 'Na�ve' -> 'Naïve')."""

    def repair(match: re.Match) -> str:
        word = match.group(0)
        pattern = re.compile("^" + re.escape(word).replace("�", ".") + "$", re.IGNORECASE)
        for candidate in sorted(vocab):
            if pattern.match(candidate):
                fixed = "".join(c if w == "�" else w for w, c in zip(word, candidate))
                return fixed
        return word.replace("�", "")

    if "�" not in text:
        return text
    return re.sub(r"[A-Za-zÀ-ÿ�]*�[A-Za-zÀ-ÿ�]*", repair, text)


def _center(rect: pymupdf.Rect) -> pymupdf.Point:
    return pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def clean_table(raw: list[list[str | None]], vocab: set[str]) -> list[list[str]]:
    """Turn PyMuPDF's raw grid into clean rows.

    The raw grid splits every wrapped line of a cell into its own row, splits two-line
    headers, and marks horizontally merged cells with ``None``. We undo all of that so
    each row of the result is one real row of the printed table.
    """
    # 1. spanned cells (None) repeat the cell to their left; fix unmapped characters
    grid: list[list[str]] = []
    for row in raw:
        new_row: list[str] = []
        for cell in row:
            if cell is None:
                cell = new_row[-1] if new_row else ""
            new_row.append(fix_replacement_chars(cell.strip(), vocab))
        grid.append(new_row)
    if not grid:
        return []

    # 2. a cell holding several stacked values (multirow layout) becomes several rows
    expanded: list[list[str]] = []
    for row in grid:
        counts = [c.count("\n") for c in row]
        k = max(counts)
        if k >= 1 and sum(1 for n in counts if n == k) >= 2 and all(n in (0, k) for n in counts):
            for i in range(k + 1):
                expanded.append([c.split("\n")[i] if n == k else c for c, n in zip(row, counts)])
        else:
            expanded.append([join_lines(c, vocab) for c in row])
    grid = expanded

    # 3. a column with at most one value is a header word split off its neighbour
    ncols = len(grid[0])
    keep = []
    for c in range(ncols):
        filled = sum(1 for row in grid if row[c])
        if c > 0 and filled <= 1:
            for row in grid:
                if row[c]:
                    row[c - 1] = join_fragments(row[c - 1], row[c], vocab)
        else:
            keep.append(c)
    grid = [[row[c] for c in keep] for row in grid]

    # 4. a row continues the row above (wrapped text) when its first cell is empty or
    #    the first cell above ends in a hyphen ("Linear / logistic re-" + "gression")
    merged: list[list[str]] = []
    for i, row in enumerate(grid):
        if i > 0 and merged and (not row[0] or merged[-1][0].endswith("-")):
            prev = merged[-1]
            merged[-1] = [join_fragments(p, r, vocab) if r else p for p, r in zip(prev, row)]
        else:
            merged.append(row)
    return merged


def table_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(h or " " for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell or " " for cell in row) + " |" for row in body]
    return "\n".join(lines)


def table_to_facts(rows: list[list[str]]) -> str:
    """One sentence per row ("Kernel SVM: Scales to big data = slow; ...").

    Embedding models understand these much better than a pipe-separated grid, and the
    LLM can quote them directly.
    """
    if len(rows) < 2:
        return ""
    header = rows[0]
    facts = []
    for row in rows[1:]:
        name = row[0]
        pairs = [f"{h or 'value'} = {v}" for h, v in zip(header[1:], row[1:]) if v]
        facts.append(f"- {name}: " + "; ".join(pairs))
    return "\n".join(facts)


# ----------------------------------------------------------------------------
# The extractor
# ----------------------------------------------------------------------------
class BookExtractor:
    def __init__(self, pdf_path: Path, figures_dir: Path, figure_descriptions: dict[str, dict] | None = None):
        self.pdf_path = Path(pdf_path)
        self.figures_dir = Path(figures_dir)
        self.figure_descriptions = figure_descriptions or {}
        self.doc = self._open(self.pdf_path)
        self.vocab = build_vocabulary(self.doc)
        self.chapter_number = ""
        self.section = "Front matter"
        self.section_titles: dict[str, str] = {}   # "3.4" -> "3.4 The Bias–Variance Trade-off"

    # -- opening / validation ---------------------------------------------------
    @staticmethod
    def _open(pdf_path: Path) -> pymupdf.Document:
        if not pdf_path.exists():
            raise PDFReadError(f"PDF not found: {pdf_path}")
        try:
            doc = pymupdf.open(pdf_path)
        except Exception as exc:  # corrupt or not a PDF at all
            raise PDFReadError(f"'{pdf_path.name}' is damaged or is not a PDF file") from exc
        if doc.needs_pass:
            raise PDFReadError(f"'{pdf_path.name}' is password protected")
        if doc.page_count == 0:
            raise PDFReadError(f"'{pdf_path.name}' has no pages")
        if not any(page.get_text().strip() for page in doc):
            raise PDFReadError(f"'{pdf_path.name}' contains no extractable text (scanned PDF?)")
        return doc

    # -- page level -----------------------------------------------------------
    def _blocks(self, page: pymupdf.Page) -> list[_Block]:
        info = page.get_text("dict")
        blocks = []
        for b in info["blocks"]:
            if b["type"] != 0:
                continue
            spans = [s for line in b["lines"] for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "\n".join("".join(s["text"] for s in line["spans"]) for line in b["lines"])
            blocks.append(
                _Block(
                    number=b["number"],
                    rect=pymupdf.Rect(b["bbox"]),
                    text=text.strip(),
                    max_size=max(s["size"] for s in spans),
                    first_bold="Bold" in spans[0]["font"] or bool(spans[0]["flags"] & 16),
                    lines=[(pymupdf.Rect(line["bbox"]), "".join(s["text"] for s in line["spans"]).strip())
                           for line in b["lines"]],
                )
            )
        return sorted(blocks, key=lambda b: (round(b.rect.y0, 1), b.rect.x0))

    @staticmethod
    def _is_page_furniture(block: _Block) -> bool:
        if block.rect.y1 <= HEADER_BOTTOM:
            return True  # running head
        if block.rect.y0 >= FOOTER_TOP and re.fullmatch(r"[0-9ivxlc]+", block.text.strip()):
            return True  # page number
        return False

    @staticmethod
    def _boxes(page: pymupdf.Page) -> list[pymupdf.Rect]:
        """Shaded rectangles used for definitions, worked examples, key ideas, summaries."""
        rects: list[pymupdf.Rect] = []
        for d in page.get_drawings():
            fill, r = d.get("fill"), d["rect"]
            if fill is None or r.width < 200 or r.height < 15:
                continue
            if tuple(round(f, 2) for f in fill[:3]) == WHITE:
                continue  # white plot backgrounds are not boxes
            if not any(abs(r.y0 - o.y0) < 1 and abs(r.y1 - o.y1) < 1 for o in rects):
                rects.append(r)
        return rects

    def _update_section(self, block: _Block) -> bool:
        """Track chapter/section headings. Returns True if the block was a heading."""
        text = " ".join(block.text.split())
        if block.max_size >= CHAPTER_FONT_MIN:
            numbered = re.fullmatch(r"([0-9]+|[A-Z])\s+(.+)", text)
            if re.fullmatch(r"[0-9]+|[A-Z]", text):
                self.chapter_number = text
            elif numbered and block.lines and block.lines[0][1] == numbered.group(1):
                self.chapter_number = numbered.group(1)  # number and title in one block
                self.section = text
            else:
                self.section = f"{self.chapter_number} {text}".strip() if self.chapter_number else text
            return True
        if SECTION_FONT[0] <= block.max_size <= SECTION_FONT[1] and block.first_bold:
            if text.lower() == "exercises":
                self.section = f"Exercises (Chapter {self.chapter_number})"
            else:
                self.section = text
                m = SECTION_RE.match(text)
                if m:
                    self.section_titles[f"{m.group(1)}.{m.group(2)}"] = text
            return True
        return False

    # -- tables -----------------------------------------------------------------
    def _tables(self, page: pymupdf.Page, blocks: list[_Block]) -> tuple[list[Element], list[pymupdf.Rect]]:
        captions = [b for b in blocks if TAB_CAPTION_RE.match(b.text)]
        if not captions:
            return [], []
        found = page.find_tables().tables
        elements, areas = [], []
        for cap in captions:
            below = [t for t in found if t.bbox[1] >= cap.rect.y1 - 3]
            if not below:
                log.warning("p%d: no table grid found under '%s'", page.number + 1, cap.text[:40])
                continue
            tab = min(below, key=lambda t: t.bbox[1] - cap.rect.y1)
            found.remove(tab)
            rows = clean_table(tab.extract(), self.vocab)
            label = "Table " + TAB_CAPTION_RE.match(cap.text).group(1)
            caption = join_lines(cap.text, self.vocab)
            text = "\n".join(
                [caption, "", table_to_markdown(rows), "", "Row by row:", table_to_facts(rows)]
            )
            elements.append(
                Element(kind="table", page=page.number + 1, section=self.section, text=text,
                        label=label, caption=caption, rows=rows, y0=cap.rect.y0)
            )
            areas.append(pymupdf.Rect(tab.bbox) | cap.rect)
        return elements, areas

    # -- figures ----------------------------------------------------------------
    def _figure_area(self, page: pymupdf.Page, caption: _Block, blocks: list[_Block],
                     boxes: list[pymupdf.Rect]) -> pymupdf.Rect:
        """Figures sit directly above their caption. The area starts below the nearest
        body-size text (or shaded box) above the caption."""
        top = HEADER_BOTTOM
        for b in blocks:
            if b is caption or b.rect.y1 > caption.rect.y0 + 1:
                continue
            if b.max_size >= BODY_FONT_MIN or FIG_CAPTION_RE.match(b.text) or TAB_CAPTION_RE.match(b.text):
                top = max(top, b.rect.y1)
        for r in boxes:
            if r.y1 <= caption.rect.y0:
                top = max(top, r.y1)
        area = pymupdf.Rect(page.rect.x0, top, page.rect.x1, caption.rect.y0)
        content = pymupdf.Rect()
        for d in page.get_drawings():
            if d["rect"].intersects(area) and d["rect"].y0 >= top - 1:
                content |= d["rect"] & area
        for b in blocks:
            if b.rect.y0 >= top - 1 and b.rect.y1 <= caption.rect.y0 + 1 and b.max_size < BODY_FONT_MIN:
                content |= b.rect
        if content.is_empty or content.is_infinite:
            content = area
        return content + (-6, -6, 6, 4)

    def _figures(self, page: pymupdf.Page, blocks: list[_Block], boxes: list[pymupdf.Rect]
                 ) -> tuple[list[Element], list[pymupdf.Rect]]:
        elements, areas = [], []
        for cap in [b for b in blocks if FIG_CAPTION_RE.match(b.text)]:
            label = "Figure " + FIG_CAPTION_RE.match(cap.text).group(1)
            area = self._figure_area(page, cap, blocks, boxes)
            inside = [b for b in blocks
                      if b is not cap and area.contains(_center(b.rect)) and b.max_size < BODY_FONT_MIN]
            pieces = (" ".join(b.text.split()) for b in sorted(inside, key=lambda b: (b.rect.y0, b.rect.x0)))
            # axis tick numbers ("0.2", "−1") carry no meaning on their own
            figure_text = " | ".join(t for t in pieces if not re.fullmatch(r"[−\-–0-9.,\s]+", t))

            image_name = label.replace(" ", "_") + ".png"
            self.figures_dir.mkdir(parents=True, exist_ok=True)
            page.get_pixmap(clip=area & page.rect, dpi=160).save(self.figures_dir / image_name)

            caption = join_lines(cap.text, self.vocab)
            described = self.figure_descriptions.get(label, {})
            description = described.get("description", "")
            parts = [caption]
            if description:
                parts += ["", "Description of the figure: " + description]
            if figure_text:
                parts += ["", "Text printed inside the figure: " + figure_text]
            elements.append(
                Element(kind="figure", page=page.number + 1, section=self.section, text="\n".join(parts),
                        label=label, caption=caption, figure_text=figure_text,
                        description=description, image=image_name, y0=area.y0)
            )
            areas.append(area | cap.rect)
        return elements, areas

    # -- formulas ---------------------------------------------------------------
    @staticmethod
    def _linear_formulas(page: pymupdf.Page, blocks: list[_Block]) -> tuple[dict[int, str], set[int]]:
        """Rewrite numbered display formulas on one line.

        LaTeX typesets a fraction as numerator / bar / denominator on three levels, so
        plain text extraction gives "sigmoid(z) = 1 1 + e−z". We find the fraction bars
        (thin horizontal drawings) and, character by character, rebuild
        "sigmoid(z) = (1) / (1 + e−z)".
        """
        bars = [d["rect"] for d in page.get_drawings() if d["rect"].height < 1.5 and 5 < d["rect"].width < 300]
        if not bars:
            return {}, set()
        raw = {b["number"]: b for b in page.get_text("rawdict")["blocks"] if b["type"] == 0}
        out: dict[int, str] = {}
        absorbed: set[int] = set()
        for eq_block in [b for b in blocks if EQ_NUMBER_RE.search(b.text.strip())]:
            group = [b for b in blocks if b.rect.y0 < eq_block.rect.y1 and b.rect.y1 > eq_block.rect.y0]
            area = pymupdf.Rect()
            for b in group:
                area |= b.rect
            # bars have zero height, so Rect.intersects() (which ignores empty rects) can't be used
            my_bars = [r for r in bars if area.x0 <= r.x1 and r.x0 <= area.x1 and area.y0 - 3 <= r.y0 <= area.y1 + 3]
            if not my_bars:
                continue
            pieces: list[tuple[float, str]] = []
            parts = {i: {"num": "", "den": ""} for i in range(len(my_bars))}
            for b in group:
                for line in raw[b.number]["lines"]:
                    biggest = max((span["size"] for span in line["spans"]), default=0)
                    chars = []
                    for span in line["spans"]:
                        small = span["size"] < 0.8 * biggest  # superscript, e.g. the "−z" in e^(−z)
                        for k, c in enumerate(span["chars"]):
                            if small:
                                c = dict(c, c=("^(" if k == 0 else "") + c["c"] + (")" if k == len(span["chars"]) - 1 else ""))
                            chars.append(c)
                    if not chars:
                        continue
                    ys = sorted((c["bbox"][1] + c["bbox"][3]) / 2 for c in chars)
                    line_y = ys[len(ys) // 2]
                    run_x, run = None, ""
                    for c in chars:
                        cx = (c["bbox"][0] + c["bbox"][2]) / 2
                        hit = next((i for i, r in enumerate(my_bars)
                                    if r.x0 - 1 <= cx <= r.x1 + 1 and abs(line_y - r.y0) < 14), None)
                        if hit is None:
                            run_x = c["bbox"][0] if run_x is None else run_x
                            run += c["c"]
                            continue
                        if run.strip():
                            pieces.append((run_x, run.strip()))
                        run_x, run = None, ""
                        side = "num" if line_y < my_bars[hit].y0 else "den"
                        parts[hit][side] += c["c"]
                    if run.strip():
                        pieces.append((run_x, run.strip()))
            for i, r in enumerate(my_bars):
                if parts[i]["num"].strip() and parts[i]["den"].strip():
                    pieces.append((r.x0, f"({parts[i]['num'].strip()}) / ({parts[i]['den'].strip()})"))
            text = " ".join(t for _, t in sorted(pieces, key=lambda x: x[0]))
            text = re.sub(r"\s+([.,])", r"\1", re.sub(r"\s+", " ", text)).replace(")^(", "")
            out[eq_block.number] = text
            absorbed.update(b.number for b in group if b is not eq_block)
        return out, absorbed

    # -- text -------------------------------------------------------------------
    @staticmethod
    def _role(first_text: str) -> str:
        t = first_text.lstrip()
        if t.startswith("Definition"):
            return "definition"
        if t.startswith("Worked Example"):
            return "worked_example"
        if t.startswith("Chapter Summary"):
            return "summary"
        if t.startswith(("Key Idea", "Avoid")):
            return "key_idea"
        return "paragraph"

    def extract(self) -> list[Element]:
        elements: list[Element] = []
        units: list[_Unit] = []

        for page in self.doc:
            pno = page.number + 1
            blocks = [b for b in self._blocks(page) if not self._is_page_furniture(b)]
            if any(b.text.strip() == "Contents" for b in blocks):
                continue  # table of contents adds nothing but noise to search
            blocks = [b for b in blocks if ". . . . ." not in b.text]  # contents continued

            boxes = self._boxes(page)
            page_units: list[_Unit] = []
            box_unit: dict[int, _Unit] = {}

            # tables and figures need the section that is active at their position,
            # so we interleave: first compute their areas, then walk blocks in order.
            saved_section = self.section
            t_elems, t_areas = self._tables(page, blocks)
            f_elems, f_areas = self._figures(page, blocks, boxes)
            self.section = saved_section
            special = sorted(
                [(e.y0, e, a) for e, a in zip(t_elems, t_areas)] + [(e.y0, e, a) for e, a in zip(f_elems, f_areas)],
                key=lambda x: x[0],
            )
            special_areas = [a for _, _, a in special]
            formula_text, absorbed = self._linear_formulas(page, blocks)

            for block in blocks:
                # emit tables/figures that start above this block, with the current section
                while special and special[0][0] <= block.rect.y0:
                    _, elem, _ = special.pop(0)
                    elem.section = self.section
                    elements.append(elem)
                if any(a.contains(_center(block.rect)) or a.contains(block.rect) for a in special_areas):
                    continue
                if block.number in absorbed or self._update_section(block):
                    continue
                text = formula_text.get(block.number) or join_lines(block.text, self.vocab)
                eq = EQ_NUMBER_RE.search(block.text.strip())
                box_idx = next((i for i, r in enumerate(boxes) if r.contains(pymupdf.Point(block.rect.x0 + 2, block.cy))), None)

                if box_idx is not None and box_idx in box_unit:
                    unit = box_unit[box_idx]
                    unit.parts.append(text)
                elif eq and box_idx is None and (page_units or units):
                    unit = (page_units or units)[-1]  # a display formula belongs to the paragraph above it
                    unit.parts.append(text)
                elif (not page_units and units and text[:1].islower()):
                    unit = units[-1]  # paragraph or box continued from the previous page
                    unit.parts.append(text)
                    if box_idx is not None:
                        box_unit[box_idx] = unit
                else:
                    unit = _Unit(page=pno, section=self.section, y0=block.rect.y0, role=self._role(text))
                    unit.parts.append(text)
                    page_units.append(unit)
                    if box_idx is not None:
                        box_unit[box_idx] = unit
                if eq:
                    unit.equations.append(eq.group(1))
            for _, elem, _ in special:
                elem.section = self.section
                elements.append(elem)
            units.extend(page_units)

        for u in units:
            text = "\n".join(u.parts)
            if u.section.startswith("Exercises"):
                u.role = "exercises"
            label = ", ".join(f"Equation ({e})" for e in u.equations)
            elements.append(
                Element(kind="formula" if u.equations else "text", page=u.page, section=u.section,
                        text=text, label=label, role=u.role, y0=u.y0)
            )
        # LaTeX lets figures/tables float onto the next section's page; their number
        # tells us the section they belong to ("Figure 3.4.1" -> "3.4 ...").
        for e in elements:
            if e.kind in ("table", "figure"):
                number = e.label.split()[-1]
                prefix = ".".join(number.split(".")[:2])
                e.section = self.section_titles.get(prefix, e.section)
        elements.sort(key=lambda e: (e.page, e.y0))
        return elements


def load_figure_descriptions(path: Path) -> dict[str, dict]:
    if not path.exists():
        log.warning("No figure descriptions file at %s - figures will be searchable by caption only", path)
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {item["label"]: item for item in data.get("figures", [])}


def extract_book(pdf_path: Path, figures_dir: Path, descriptions_path: Path) -> list[Element]:
    extractor = BookExtractor(pdf_path, figures_dir, load_figure_descriptions(descriptions_path))
    return extractor.extract()


def write_extraction_report(elements: list[Element], out_dir: Path) -> Path:
    """Save everything that was extracted, so it can be checked by eye (tip from the task)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "elements.json").write_text(
        json.dumps([e.to_dict() for e in elements], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    lines = ["# Extraction report", ""]
    counts: dict[str, int] = {}
    for e in elements:
        counts[e.kind] = counts.get(e.kind, 0) + 1
    lines.append("Counts: " + ", ".join(f"{k} = {v}" for k, v in sorted(counts.items())))
    for e in elements:
        head = f"## p.{e.page} | {e.section} | {e.kind}" + (f" | {e.label}" if e.label else "")
        lines += ["", head, "", e.text]
    path = out_dir / "extraction_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":  # python -m app.ingest.extract
    from app.config import settings

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    els = extract_book(settings.pdf_path, settings.figures_dir, settings.figure_descriptions_path)
    report = write_extraction_report(els, settings.processed_dir)
    print(f"{len(els)} elements -> {report}")
