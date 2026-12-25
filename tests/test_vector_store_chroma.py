"""Tests for the embedded Chroma vector store adapter."""

import logging
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("CHROMA_PERSIST_DIR", tempfile.mkdtemp(prefix="chroma-tests-"))

from chunking import chunk_text  # noqa: E402
from vector_store_chroma import ChromaVectorStore  # noqa: E402


def test_chroma_store_logs_no_telemetry_errors(caplog):
    caplog.set_level(logging.ERROR, logger="chromadb")
    store = ChromaVectorStore()
    chunks = chunk_text("Vector databases store embeddings.", document_id="doc1")
    store.upsert_chunks(chunks, [[0.1, 0.2, 0.3]] * len(chunks))

    telemetry_errors = [r for r in caplog.records if "telemetry" in r.getMessage().lower()]
    assert telemetry_errors == []
