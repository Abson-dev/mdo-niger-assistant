"""fetch_documents.py with a fake opener: robots.txt respected, size and SHA-256 checked, files already there skipped.
Nothing here reaches the network."""
import csv
import hashlib

import fetch_documents as fd

PDF = b"%PDF-1.4\n" + b"x" * 3000


def row(id_, url, body=PDF, **kw):
    return {"id": id_, "file": f"{id_.lower()}.pdf", "title": f"Title {id_}", "url": url, "landing_page": "https://example.org/",
            "size_kb": f"{len(body) / 1024:.0f}", "sha256": hashlib.sha256(body).hexdigest(), **kw}


class Fake:
    """A fake web: robots.txt and files by URL; records every URL asked for."""

    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def __call__(self, url):
        self.asked.append(url)
        page = self.pages.get(url, (404, b""))
        if isinstance(page, Exception):
            raise page
        return page


def test_fetches_checks_and_skips_what_is_there(tmp_path):
    web = Fake({"https://a.org/robots.txt": (200, b"User-agent: *\nDisallow: /private/\n"), "https://a.org/doc1.pdf": (200, PDF)})
    rows = [row("D1", "https://a.org/doc1.pdf")]
    out = fd.fetch(rows, tmp_path, web, delay=0, log=lambda *_: None)
    assert out["fetched"] == ["D1"] and (tmp_path / "files" / "d1.pdf").read_bytes() == PDF
    web.asked.clear()
    again = fd.fetch(rows, tmp_path, web, delay=0, log=lambda *_: None)
    assert again["present"] == ["D1"] and not web.asked  # already there with the right SHA-256: nothing is asked


def test_robots_txt_is_respected_and_the_refused_are_listed_for_a_download_by_hand(tmp_path):
    web = Fake({"https://a.org/robots.txt": (200, b"User-agent: *\nDisallow: /private/\n"), "https://a.org/private/doc.pdf": (200, PDF),
                "https://b.org/robots.txt": (403, b""), "https://b.org/doc.pdf": (200, PDF),
                "https://c.org/robots.txt": (500, b""), "https://c.org/doc.pdf": (200, PDF),
                "https://d.org/robots.txt": OSError("no route"), "https://d.org/doc.pdf": (200, PDF),
                "https://e.org/doc.pdf": (200, PDF)})  # no robots.txt (404): allowed
    rows = [row("P1", "https://a.org/private/doc.pdf"), row("P2", "https://b.org/doc.pdf"), row("P3", "https://c.org/doc.pdf"),
            row("P4", "https://d.org/doc.pdf"), row("P5", "https://e.org/doc.pdf"), row("P6", "javascript:alert(1)")]
    out = fd.fetch(rows, tmp_path, web, delay=0, log=lambda *_: None)
    assert out["fetched"] == ["P5"]
    reasons = {m["id"]: m["reason"] for m in out["manual"]}
    assert reasons == {"P1": "disallowed by robots.txt", "P2": "disallowed by robots.txt", "P3": "robots.txt could not be read",
                       "P4": "robots.txt could not be read", "P6": "not an http or https URL"}
    for url in ("https://a.org/private/doc.pdf", "https://b.org/doc.pdf", "https://c.org/doc.pdf", "https://d.org/doc.pdf"):
        assert url not in web.asked, url
    with open(tmp_path / "manual_download.csv", encoding="utf-8") as f:
        listed = list(csv.DictReader(f))
    assert {r["id"] for r in listed} == set(reasons) and listed[0]["url"] == "https://a.org/private/doc.pdf"


def test_a_file_that_differs_from_the_manifest_is_not_kept(tmp_path):
    other = b"%PDF-1.4\n" + b"y" * 3000
    web = Fake({"https://a.org/robots.txt": (404, b""), "https://a.org/sha.pdf": (200, other), "https://a.org/size.pdf": (200, PDF + b"z" * 9000),
                "https://a.org/page.pdf": (200, b"<html>bot check</html>"), "https://a.org/gone.pdf": (404, b"")})
    rows = [row("S1", "https://a.org/sha.pdf"), row("S2", "https://a.org/size.pdf"), row("S3", "https://a.org/page.pdf"), row("S4", "https://a.org/gone.pdf")]
    out = fd.fetch(rows, tmp_path, web, delay=0, log=lambda *_: None)
    reasons = {m["id"]: m["reason"] for m in out["manual"]}
    assert reasons["S1"].startswith("SHA-256 differs") and reasons["S2"].startswith("size") and "did not send a PDF" in reasons["S3"] and reasons["S4"] == "HTTP 404"
    assert not out["fetched"] and not list((tmp_path / "files").iterdir())


def test_the_user_agent_is_generic():
    assert "@" not in fd.USER_AGENT and "compatible" in fd.USER_AGENT
