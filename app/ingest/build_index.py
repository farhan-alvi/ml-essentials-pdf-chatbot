"""Build (or rebuild) the search index from the PDF.

    python -m app.ingest.build_index            # build if missing or out of date
    python -m app.ingest.build_index --force    # always rebuild

The index is also built automatically the first time the API starts.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
import time
from pathlib import Path

from app.config import settings
from app.ingest.chunker import make_chunks
from app.ingest.extract import extract_book, write_extraction_report
from app.retrieval.index import Embedder, SearchIndex, file_sha256

log = logging.getLogger(__name__)
INDEX_VERSION = 1  # bump when chunking/extraction logic changes


def expected_meta(pdf_path: Path, descriptions_path: Path, model_name: str) -> dict:
    return {
        "index_version": INDEX_VERSION,
        "pdf_sha256": file_sha256(pdf_path),
        "pdf_name": pdf_path.name,
        "figure_descriptions_sha256": file_sha256(descriptions_path) if descriptions_path.exists() else "",
        "embedding_model": model_name,
    }


def index_is_fresh(index_dir: Path, meta: dict) -> bool:
    import json

    meta_file = index_dir / "meta.json"
    if not (meta_file.exists() and (index_dir / "faiss.index").exists() and (index_dir / "chunks.json").exists()):
        return False
    saved = json.loads(meta_file.read_text(encoding="utf-8"))
    return all(saved.get(k) == v for k, v in meta.items())


def build_index(pdf_path: Path, index_dir: Path, embedder: Embedder,
                figures_dir: Path | None = None, descriptions_path: Path | None = None,
                processed_dir: Path | None = None) -> SearchIndex:
    """Extract -> chunk -> embed -> save. The new index is written to a temporary folder
    and only then moved into place, so a failed build never destroys a working index."""
    figures_dir = figures_dir or settings.figures_dir
    descriptions_path = descriptions_path or settings.figure_descriptions_path
    processed_dir = processed_dir or settings.processed_dir

    started = time.perf_counter()
    elements = extract_book(pdf_path, figures_dir, descriptions_path)  # raises PDFReadError
    write_extraction_report(elements, processed_dir)
    chunks = make_chunks(elements)
    meta = expected_meta(pdf_path, descriptions_path, embedder.model_name)
    meta.update({"chunks": len(chunks),
                 "tables": sum(c.kind == "table" for c in chunks),
                 "figures": sum(c.kind == "figure" for c in chunks),
                 "formulas": sum(c.kind == "formula" for c in chunks)})
    index = SearchIndex.build(chunks, embedder, meta)

    tmp = Path(tempfile.mkdtemp(prefix="index_", dir=index_dir.parent if index_dir.parent.exists() else None))
    index.save(tmp)
    if index_dir.exists():
        shutil.rmtree(index_dir)
    shutil.move(str(tmp), str(index_dir))
    log.info("Index built: %d chunks in %.1fs", len(chunks), time.perf_counter() - started)
    return index


def load_or_build(embedder: Embedder, force: bool = False) -> SearchIndex:
    meta = expected_meta(settings.pdf_path, settings.figure_descriptions_path, embedder.model_name) \
        if settings.pdf_path.exists() else {}
    if not force and meta and index_is_fresh(settings.index_dir, meta):
        log.info("Loading existing index from %s", settings.index_dir)
        return SearchIndex.load(settings.index_dir, embedder)
    log.info("Building index from %s", settings.pdf_path)
    return build_index(settings.pdf_path, settings.index_dir, embedder)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="rebuild even if the index is up to date")
    args = parser.parse_args()
    idx = load_or_build(Embedder(settings.embedding_model), force=args.force)
    print(f"Index ready: {idx.meta}")
