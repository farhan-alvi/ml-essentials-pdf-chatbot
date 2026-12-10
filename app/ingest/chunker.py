"""Step 2: cut the extracted elements into chunks for search.

Chunking rules (see README "Chunking" for the reasoning):

* A table, a figure, a formula, a definition box and a worked example is ALWAYS one
  chunk on its own. These are never cut, whatever their size.
* Ordinary paragraphs are merged with their neighbours from the same section until a
  chunk reaches about MAX_CHARS characters (~200 tokens). A paragraph is never split.
* The exercises of one chapter become one chunk; each chapter summary is one chunk.

Each chunk carries its section, page, type and label, so every answer can cite them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from app.ingest.extract import Element

MAX_CHARS = 900
ATOMIC_ROLES = {"definition", "worked_example", "key_idea", "summary"}


@dataclass
class Chunk:
    id: str
    kind: str          # text | table | figure | formula  (the "type" returned by the API)
    page: int
    section: str
    label: str
    text: str          # what the LLM reads
    role: str = "paragraph"
    image: str = ""    # figures: PNG file name, used by the web page
    rows: list[list[str]] | None = None  # tables: header + rows, used by the web page

    @property
    def embed_text(self) -> str:
        """Text that is embedded / keyword-indexed. A short header with the section and
        label makes chunks findable by topic even when the paragraph itself does not
        repeat the topic word."""
        header = f"{self.section}"
        if self.label:
            header += f" | {self.label}"
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def _is_atomic(e: Element) -> bool:
    return e.kind in ("table", "figure", "formula") or e.role in ATOMIC_ROLES


def make_chunks(elements: list[Element], max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    buffer: list[Element] = []

    def flush() -> None:
        if not buffer:
            return
        first = buffer[0]
        chunks.append(
            Chunk(id="", kind="text", page=first.page, section=first.section, label="",
                  text="\n\n".join(e.text for e in buffer), role=first.role)
        )
        buffer.clear()

    for e in elements:
        if not e.text.strip():
            continue
        if _is_atomic(e):
            flush()
            chunks.append(
                Chunk(id="", kind=e.kind, page=e.page, section=e.section, label=e.label,
                      text=e.text, role=e.role, image=e.image, rows=e.rows)
            )
            continue
        same_group = buffer and buffer[0].section == e.section and buffer[0].role == e.role
        too_big = buffer and sum(len(b.text) for b in buffer) + len(e.text) > max_chars
        if buffer and (not same_group or (too_big and e.role != "exercises")):
            flush()
        buffer.append(e)
    flush()

    for i, c in enumerate(chunks):
        c.id = f"c{i:03d}"
    return chunks
