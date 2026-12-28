"""The web UI is served by the API itself: no build step, no CDN."""

import re
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from contract_intel.main import WEB_DIR
from tests.pdf_factory import make_pdf


def test_root_redirects_to_the_app(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/app/"


def test_index_page_is_served(client: TestClient) -> None:
    response = client.get("/app/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Contract Intelligence" in response.text


def test_scripts_are_served_as_javascript(client: TestClient) -> None:
    for path in ("/app/app.js", "/app/vendor/pdf.min.mjs", "/app/vendor/pdf.worker.min.mjs"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith("text/javascript"), path


def test_stylesheet_and_fonts_are_served(client: TestClient) -> None:
    assert client.get("/app/app.css").headers["content-type"].startswith("text/css")
    font = client.get("/app/fonts/public-sans-latin-wght-normal.woff2")
    assert font.status_code == 200
    assert font.headers["content-type"] == "font/woff2"


def test_every_file_the_page_references_exists() -> None:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="([^"#]+)"', html)
    assert refs
    for ref in refs:
        if ref.startswith("data:"):
            continue
        assert (WEB_DIR / ref).is_file(), ref


def test_every_local_import_and_font_exists() -> None:
    for script in WEB_DIR.glob("*.js"):
        for ref in re.findall(r'from "(\./[^"]+)"', script.read_text(encoding="utf-8")):
            assert (WEB_DIR / ref).is_file(), f"{script.name} imports {ref}"
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")
    for ref in re.findall(r'url\("([^"]+)"\)', css):
        assert (WEB_DIR / ref).is_file(), ref


def test_page_uses_no_external_hosts() -> None:
    for name in ("index.html", "app.css", "app.js", "api.js", "viewer.js"):
        text = (WEB_DIR / name).read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text, name


def test_the_ui_never_writes_untrusted_text_with_innerhtml() -> None:
    for name in ("app.js", "api.js", "viewer.js"):
        text = (WEB_DIR / name).read_text(encoding="utf-8")
        assert "innerHTML" not in text, name
        assert "insertAdjacentHTML" not in text, name


def test_original_pdf_can_be_fetched(client: TestClient, tmp_path: Path) -> None:
    data = make_pdf([["Payment is due within thirty days of the invoice date."]])
    uploaded = client.post("/documents", files={"file": ("deal.pdf", data, "application/pdf")})
    assert uploaded.status_code == 201
    document_id = uploaded.json()["id"]

    response = client.get(f"/documents/{document_id}/file")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline")
    assert response.content == data


def test_file_for_unknown_document_is_404(client: TestClient) -> None:
    assert client.get(f"/documents/{uuid.uuid4()}/file").status_code == 404


def test_file_missing_on_disk_is_404(client: TestClient, tmp_path: Path) -> None:
    data = make_pdf([["Payment is due within thirty days of the invoice date."]])
    document_id = client.post(
        "/documents", files={"file": ("deal.pdf", data, "application/pdf")}
    ).json()["id"]
    (tmp_path / f"{document_id}.pdf").unlink()
    response = client.get(f"/documents/{document_id}/file")
    assert response.status_code == 404
    assert "no longer stored" in response.json()["detail"]


def test_sample_contracts_are_served_and_are_pdfs(client: TestClient) -> None:
    for name in ("consulting-insurance-trap", "freelancer-one-sided", "saas-subscription"):
        r = client.get(f"/app/samples/{name}.pdf")
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.content.startswith(b"%PDF-")


def test_viewer_cleanup_cannot_block_the_next_document() -> None:
    """Regression: PDFDocumentProxy.destroy is not always there; calling it threw inside
    close() and left the previous contract on screen when another one was selected."""
    from importlib.resources import files

    script = (files("contract_intel") / "web" / "viewer.js").read_text(encoding="utf-8")
    assert "this.pdf.destroy()" not in script
    assert "this.loadingTask.destroy()" in script
