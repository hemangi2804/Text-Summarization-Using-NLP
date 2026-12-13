"""End-to-end tests against the FastAPI application."""

from __future__ import annotations

import io


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["extractive_available"] is True


def test_config_endpoint(client):
    body = client.get("/api/config").json()
    assert "short" in body["length_presets"]
    assert ".pdf" in body["supported_extensions"]


def test_index_page_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Summarize" in response.text


def test_static_assets_are_served(client):
    assert client.get("/static/css/style.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200


def test_openapi_schema(client):
    schema = client.get("/openapi.json").json()
    assert "/api/summarize" in schema["paths"]


def test_summarize_text(client, sample_text):
    response = client.post(
        "/api/summarize",
        json={"text": sample_text, "length": "short", "engine": "extractive"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]
    assert body["engine"] == "extractive"
    assert body["stats"]["summary_word_count"] < body["stats"]["original_word_count"]


def test_summarize_bullets(client, sample_text):
    response = client.post(
        "/api/summarize",
        json={
            "text": sample_text,
            "length": "medium",
            "engine": "extractive",
            "output_format": "bullets",
        },
    )
    assert response.status_code == 200
    assert response.json()["summary"].lstrip().startswith("- ")


def test_empty_text_is_rejected(client):
    response = client.post("/api/summarize", json={"text": "   "})
    assert response.status_code == 422


def test_missing_text_field_is_rejected(client):
    assert client.post("/api/summarize", json={}).status_code == 422


def test_invalid_length_is_rejected(client):
    response = client.post(
        "/api/summarize", json={"text": "some text here", "length": "enormous"}
    )
    assert response.status_code == 422


def test_file_upload_summarises(client, sample_text):
    files = {"file": ("article.txt", io.BytesIO(sample_text.encode()), "text/plain")}
    response = client.post(
        "/api/summarize/file",
        files=files,
        data={"length": "short", "engine": "extractive"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]
    assert body["source"]["filename"] == "article.txt"


def test_file_upload_rejects_bad_extension(client):
    files = {"file": ("data.xlsx", io.BytesIO(b"junk"), "application/octet-stream")}
    response = client.post("/api/summarize/file", files=files)
    assert response.status_code == 400
    assert "Unsupported" in response.json()["detail"]


def test_file_upload_rejects_invalid_form_values(client, sample_text):
    files = {"file": ("a.txt", io.BytesIO(sample_text.encode()), "text/plain")}
    response = client.post(
        "/api/summarize/file", files=files, data={"engine": "magic"}
    )
    assert response.status_code == 422


def test_extract_endpoint_returns_text(client):
    files = {"file": ("a.txt", io.BytesIO(b"Hello there world."), "text/plain")}
    response = client.post("/api/extract", files=files)
    assert response.status_code == 200
    assert "Hello there world" in response.json()["text"]
