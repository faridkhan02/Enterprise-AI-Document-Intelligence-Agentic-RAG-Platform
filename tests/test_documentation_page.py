import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config.config import Settings
from app.utils.custom_logger import DocumentIntelligenceLogger


@pytest.fixture
def client(tmp_path, monkeypatch):
    settings = Settings(storage_dir=tmp_path, groq_api_key="test", huggingface_token="test")
    main = importlib.import_module("app.main")
    monkeypatch.setattr(
        main,
        "DocumentIntelligenceLogger",
        lambda: DocumentIntelligenceLogger(tmp_path / "logs"),
    )
    with TestClient(main.create_app(settings)) as test_client:
        yield test_client


def test_docs_renders_readme_as_project_documentation(client):
    response = client.get("/docs")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Enterprise Document Intelligence System</h1>" in response.text
    assert "<table>" in response.text
    assert "DOCUMENTATION_TOC" not in response.text
    assert '<details open><summary><a href="#enterprise-document-intelligence-system">' in response.text
    assert '<details><summary><a href="#key-features">Key Features</a></summary>' in response.text
    assert '<a href="#document-chat">Document Chat</a>' in response.text
    assert "API Reference" in response.text
    assert "swagger-ui" not in response.text


def test_api_reference_keeps_swagger_and_openapi_available(client):
    response = client.get("/api-reference")

    assert response.status_code == 200
    assert "swagger-ui" in response.text
    assert client.get("/openapi.json").status_code == 200


def test_docs_sanitizes_readme_html(client, tmp_path, monkeypatch):
    main = importlib.import_module("app.main")
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Safe documentation\n\n<script>alert('unsafe')</script>\n\n"
        "[unsafe](javascript:alert(1))",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "PROJECT_README", readme)

    response = client.get("/docs")

    assert response.status_code == 200
    assert "<script>" not in response.text
    assert 'href="javascript:' not in response.text


def test_docs_blocks_unsafe_attributes_urls_and_images(client, tmp_path, monkeypatch):
    main = importlib.import_module("app.main")
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Safe documentation\n\n"
        "<script>alert('unsafe')</script>\n\n"
        '<p onclick="alert(1)">Safe paragraph</p>\n\n'
        '<a href="javascript:alert(1)">Unsafe link</a>\n\n'
        '<a href="https://example.com">Safe link</a>\n\n'
        '<img src="https://example.com/image.png" alt="Remote image" '
        'onerror="alert(1)">\n\n'
        '<img src="edis_probelem_statement_and_diagram/../secret.png" '
        'alt="Traversal image">\n\n'
        '<img src="edis_probelem_statement_and_diagram/local.png" '
        'alt="Local image" title="Architecture">\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "PROJECT_README", readme)

    response = client.get("/docs")

    assert response.status_code == 200
    assert "<script>alert('unsafe')</script>" not in response.text
    assert "alert(1)" not in response.text
    assert "onclick=" not in response.text
    assert "onerror=" not in response.text
    assert "javascript:" not in response.text
    assert 'href="https://example.com"' in response.text
    assert "https://example.com/image.png" not in response.text
    assert "secret.png" not in response.text
    assert 'src="edis_probelem_statement_and_diagram/local.png"' in response.text
    assert 'alt="Local image"' in response.text
    assert 'title="Architecture"' in response.text


def test_docs_supports_local_architecture_images_and_mermaid_safely(client, tmp_path, monkeypatch):
    main = importlib.import_module("app.main")
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Architecture\n\n"
        "![System architecture](edis_probelem_statement_and_diagram/edis_feature_flow.png)\n\n"
        "![Remote image](https://example.com/image.png)\n\n"
        "```mermaid\nflowchart TD\n  A --> B\n```\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "PROJECT_README", readme)

    response = client.get("/docs")

    assert response.status_code == 200
    assert (
        '<img alt="System architecture" '
        'src="edis_probelem_statement_and_diagram/edis_feature_flow.png">'
    ) in response.text
    assert "https://example.com/image.png" not in response.text
    assert '<code class="language-mermaid">' in response.text
    assert "flowchart TD" in response.text
    assert 'securityLevel: "strict"' in response.text
    image = client.get("/edis_probelem_statement_and_diagram/edis_feature_flow.png")
    assert image.status_code == 200
    assert image.headers["content-type"].startswith("image/png")


def test_workspace_streaming_frontend_has_safe_markdown_and_stop(client):
    app_js = client.get("/static/app.js").text
    workspace_html = (
        Path(__file__).resolve().parents[1] / "app" / "ui" / "workspace.html"
    ).read_text(encoding="utf-8")

    assert "new AbortController()" in app_js
    assert "renderMarkdown" in app_js
    assert "chat-cursor" in app_js
    assert "anchor.rel = 'noopener noreferrer'" in app_js
    assert 'id="stop-btn"' in workspace_html
