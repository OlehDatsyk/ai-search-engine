"""Smoke tests for the FastAPI app: the dashboard page and read-only API routes."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Keep app data out of the working tree and make sure no real key is used.
_DATA_DIR = tempfile.mkdtemp(prefix="ai-search-engine-tests-")
os.environ.update(
    {
        "OPENAI_API_KEY": "",
        "VECTOR_DB_PROVIDER": "chroma",
        "SQLITE_DB_PATH": os.path.join(_DATA_DIR, "app_data.db"),
        "UPLOAD_DIR": os.path.join(_DATA_DIR, "uploads"),
        "CHROMA_PERSIST_DIR": os.path.join(_DATA_DIR, "chroma_data"),
        "ANONYMIZED_TELEMETRY": "False",
    }
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    os.chdir(ROOT)  # templates/ and static/ are resolved relative to the project root
    import main

    with TestClient(main.app) as test_client:
        yield test_client


def test_dashboard_page_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_health_reports_provider_and_missing_key(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["vector_db_provider"] == "chroma"
    assert body["openai_configured"] is False


def test_document_list_starts_empty(client):
    assert client.get("/api/documents").json() == {"documents": [], "total": 0}


def test_upload_rejects_unsupported_file_type(client):
    response = client.post(
        "/api/documents/upload",
        files={"file": ("tool.exe", b"MZ", "application/octet-stream")},
    )
    assert response.status_code == 400
