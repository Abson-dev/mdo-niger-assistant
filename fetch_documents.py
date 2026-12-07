"""Download the reference documents listed in the manifest, from their publishers, into the documents folder.

    python fetch_documents.py                      # every document of references/manifest.csv into documents/files/
    python fetch_documents.py --only MDO-001,MDO-095
    python fetch_documents.py --docs D:/mdo-documents

The documents are public reports, but many do not allow redistribution: they are fetched from the URL of the
manifest and kept on this computer (MDO_AGENT_DOCS, default documents/, ignored by Git), never in the repository.

For each document: a file already there with the SHA-256 of the manifest is skipped; otherwise the site's robots.txt
is read first (urllib.robotparser) and a URL it disallows is not fetched; the file is downloaded to a temporary name,
its size and SHA-256 are checked against the manifest, and only then is it kept. The documents not fetched (refused by
robots.txt, an error, a size or SHA-256 that differs) are listed with their link, for a download by hand, and written
to manual_download.csv in the documents folder. The User-Agent is generic and holds nothing about the user.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
import urllib.robotparser
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parent
USER_AGENT = "Mozilla/5.0 (compatible; reference-document-fetcher/1.0)"
MAX_BYTES = 60 * 1024 * 1024
# An opener takes a URL and returns (HTTP status, body). Tests pass a fake one: nothing here reaches the network in CI.
Opener = Callable[[str], tuple[int, bytes]]


def http_open(url: str, timeout: float = 60) -> tuple[int, bytes]:
    """GET a URL with the generic User-Agent; (status, body). An HTTP error returns its status and an empty body."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            body = r.read(MAX_BYTES + 1)
            return r.status, body
    except urllib.error.HTTPError as e:
        return e.code, b""


def docs_folder() -> Path:
    return Path(os.environ.get("MDO_AGENT_DOCS") or REPO / "documents")


def read_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Robots:
    """robots.txt of each site, read once with the opener. 401 or 403 on robots.txt: the site disallows everything;
    another 4xx (none): everything is allowed; a server error or no answer: nothing is fetched from that site (to be
    downloaded by hand), as the robots.txt convention asks."""

    def __init__(self, opener: Opener):
        self.opener, self.sites = opener, {}

    def allowed(self, url: str) -> tuple[bool, str]:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            return False, "not an http or https URL"
        site = f"{parts.scheme}://{parts.netloc}"
        if site not in self.sites:
            parser = urllib.robotparser.RobotFileParser(site + "/robots.txt")
            try:
                status, body = self.opener(site + "/robots.txt")
            except OSError as e:
                status, body = None, str(e).encode()
            if status is None or status >= 500:
                self.sites[site] = None
            else:
                if status in (401, 403):
                    parser.disallow_all = True
                elif status >= 400:
                    parser.allow_all = True
                else:
                    parser.parse(body.decode("utf-8", errors="replace").splitlines())
                self.sites[site] = parser
        parser = self.sites[site]
        if parser is None:
            return False, "robots.txt could not be read"
        if not parser.can_fetch(USER_AGENT, url):
            return False, "disallowed by robots.txt"
        return True, ""


def size_ok(n_bytes: int, size_kb: str) -> bool:
    """The manifest's size is in kB, rounded: within 2 kB."""
    try:
        return abs(n_bytes / 1024 - float(size_kb)) <= 2
    except ValueError:
        return True


def fetch(rows: list[dict], folder: Path, opener: Opener = http_open, delay: float = 1.0, log=print) -> dict:
    """Fetch every row into folder/files. Returns {"fetched", "present", "manual": [{id, title, url, landing_page, reason}]}."""
    files = folder / "files"
    files.mkdir(parents=True, exist_ok=True)
    robots = Robots(opener)
    out = {"fetched": [], "present": [], "manual": []}

    def manual(row: dict, reason: str) -> None:
        out["manual"].append({"id": row["id"], "title": row["title"], "url": row.get("url", ""), "landing_page": row.get("landing_page", ""), "reason": reason})
        log(f"  {row['id']}: not fetched ({reason}). Download it by hand: {row.get('url') or row.get('landing_page')}")

    for i, row in enumerate(rows):
        name = Path(row["file"]).name
        target = files / name
        if target.exists() and (not row.get("sha256") or sha256(target) == row["sha256"]):
            out["present"].append(row["id"])
            continue
        url = (row.get("url") or "").strip()
        if not url:
            manual(row, "no URL in the manifest")
            continue
        ok, why = robots.allowed(url)
        if not ok:
            manual(row, why)
            continue
        if i and delay:
            time.sleep(delay)
        try:
            status, body = opener(url)
        except OSError as e:
            manual(row, f"error: {type(e).__name__}")
            continue
        if status != 200:
            manual(row, f"HTTP {status}")
            continue
        if len(body) > MAX_BYTES:
            manual(row, f"larger than {MAX_BYTES // (1024 * 1024)} MB")
            continue
        if not body.startswith(b"%PDF"):
            manual(row, "the server did not send a PDF (a page or a bot check instead)")
            continue
        if not size_ok(len(body), row.get("size_kb", "")):
            manual(row, f"size {len(body) / 1024:.0f} kB, the manifest says {row.get('size_kb')} kB")
            continue
        if row.get("sha256") and hashlib.sha256(body).hexdigest() != row["sha256"]:
            manual(row, "SHA-256 differs from the manifest (the publisher may have changed the file)")
            continue
        part = target.with_name(target.name + ".part")
        part.write_bytes(body)
        os.replace(part, target)
        out["fetched"].append(row["id"])
        log(f"  {row['id']}: fetched ({len(body) / 1024:.0f} kB)")
    if out["manual"]:
        with open(folder / "manual_download.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "title", "url", "landing_page", "reason"])
            w.writeheader()
            w.writerows(out["manual"])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", default=None, help="documents folder (default MDO_AGENT_DOCS, else documents/)")
    p.add_argument("--manifest", default=str(REPO / "references" / "manifest.csv"))
    p.add_argument("--only", default="", help="comma-separated ids")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between two downloads")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(a.docs) if a.docs else docs_folder()
    rows = read_manifest(Path(a.manifest))
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    if only:
        rows = [r for r in rows if r["id"] in only]
    print(f"{len(rows)} documents into {folder / 'files'}")
    out = fetch(rows, folder, delay=a.delay)
    print(f"Fetched {len(out['fetched'])}, already there {len(out['present'])}, to download by hand {len(out['manual'])}"
          + (f" (listed in {folder / 'manual_download.csv'})" if out["manual"] else "") + ".")
    print("Then build the search index: python build_document_index.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
