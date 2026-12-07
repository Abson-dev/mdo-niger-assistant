"""Build the search index of the reference documents (an SQLite FTS5 file, never in the repository).

    python build_document_index.py                     # MDO_AGENT_DOCS -> MDO_AGENT_DOCS_INDEX
    python build_document_index.py --docs D:/mdo-documents --out D:/mdo-documents/index.sqlite
    python build_document_index.py --force             # rebuild even if the index is up to date

Reads the manifest (manifest.csv of the documents folder, else references/manifest.csv) and the files it lists in
files/, extracts the text page by page with pypdf, cleans it, cuts each page into passages of about 1,200 characters
(at most 1,500, with a small overlap), and writes them with the metadata of their document to an FTS5 table, tokenized
with unicode61 and remove_diacritics 2 (mdo_agent/documents.py). Records the build date, the manifest's fingerprint
(SHA-256 of the file) and one of the files, and the number of documents and passages.

Skipped, with a warning and listed in the index's documents table: files missing, encrypted (unless they open with an
empty password), or without a text layer (scanned images). A file whose SHA-256 differs from the manifest is indexed
with a warning.

For the tests, a .txt file can stand for a PDF: its pages are separated by form feeds (\\f), as pdftotext writes them.

The build writes a new file and then replaces the old one, so a failed build leaves the old index; run again, it gives
the same index. When the manifest and the files have not changed, the index is left as it is (--force rebuilds it).
Documents are untrusted: run this with python -I when you run it by hand on files from the web.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import sqlite3
import sys
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdo_agent import documents  # noqa: E402
from mdo_agent.provenance import assistant_version  # noqa: E402

DOC_COLUMNS = ["id", "file", "title", "organisation", "org_type", "year", "language", "doc_type", "topics", "url", "landing_page", "licence",
               "pages", "size_kb", "sha256"]
MIN_TEXT = 200  # fewer characters in the whole file: no text layer


class Skip(Exception):
    """A file that cannot be indexed, with the reason."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pdf_pages(path: Path) -> list[str]:
    """The text of each page of a PDF. Raises Skip for an encrypted file that does not open with an empty password."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    # pypdf warns about every odd font or object; the build reports what matters (files skipped).
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                opened = reader.decrypt("")
            except Exception as e:  # an algorithm that needs the cryptography package
                raise Skip(f"encrypted ({type(e).__name__})") from None
            if not opened:
                raise Skip("encrypted (needs a password)")
        out = []
        for page in reader.pages:
            try:
                out.append(page.extract_text() or "")
            except Exception:  # one unreadable page does not stop the file
                out.append("")
        return out
    except Skip:
        raise
    except (PdfReadError, OSError, ValueError, KeyError) as e:
        raise Skip(f"not readable as a PDF ({type(e).__name__})") from None


def file_pages(path: Path) -> list[str]:
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8").split("\f")
    return pdf_pages(path)


def read_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fingerprints(manifest: Path, rows: list[dict], files: Path) -> tuple[str, str, dict[str, str]]:
    """(SHA-256 of the manifest, SHA-256 over the files' names and contents, {id: SHA-256 of its file})."""
    h, each = hashlib.sha256(), {}
    for r in sorted(rows, key=lambda r: r["file"]):
        path = files / Path(r["file"]).name
        if path.exists():
            each[r["id"]] = sha256(path)
            h.update(f"{path.name}\0{each[r['id']]}\0".encode())
    return sha256(manifest), h.hexdigest(), each


def up_to_date(out: Path, manifest_fp: str, files_fp: str) -> bool:
    if not out.exists():
        return False
    try:
        with closing(sqlite3.connect(out.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    except sqlite3.Error:
        return False
    return meta.get("manifest_fingerprint") == manifest_fp and meta.get("files_fingerprint") == files_fp and meta.get("index_format") == str(documents.INDEX_FORMAT)


def build(folder: Path, out: Path, manifest: Path | None = None, force: bool = False, log=print) -> dict:
    """Build the index of the documents of folder into out. Returns the statistics of the build."""
    documents.require_fts5()
    t0 = time.monotonic()
    manifest = Path(manifest or documents.manifest_path(folder))
    files = folder / "files"
    rows = read_manifest(manifest)
    manifest_fp, files_fp, shas = fingerprints(manifest, rows, files)
    if not force and up_to_date(out, manifest_fp, files_fp):
        info = documents.index_info(out) or {}
        log(f"The index is up to date ({out}): {info.get('documents')} documents, {info.get('passages')} passages. --force rebuilds it.")
        return {**info, "skipped_files": [], "up_to_date": True, "seconds": round(time.monotonic() - t0, 1)}

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".building")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(f"""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE documents ({", ".join(f'"{c}" TEXT' for c in DOC_COLUMNS)}, status TEXT, reason TEXT, pages_indexed INTEGER, passages INTEGER);
        CREATE VIRTUAL TABLE passages USING fts5(doc_id UNINDEXED, page UNINDEXED, language UNINDEXED, organisation, year UNINDEXED, title, text,
                                                 tokenize='{documents.TOKENIZER}');
    """)
    skipped, n_docs, n_passages = [], 0, 0
    for r in rows:
        path = files / Path(r["file"]).name
        if not path.exists():
            txt = path.with_suffix(".txt")
            path = txt if txt.exists() else path
        status, reason, pages_done, count = "indexed", "", 0, 0
        try:
            if not path.exists():
                raise Skip("file not found")
            if r.get("sha256") and shas.get(r["id"]) and shas[r["id"]] != r["sha256"]:
                log(f"  warning: {r['id']} {path.name}: SHA-256 differs from the manifest; indexed anyway")
                reason = "SHA-256 differs from the manifest"
            pages = [documents.clean(p) for p in file_pages(path)]
            if sum(len(p) for p in pages) < MIN_TEXT:
                raise Skip("no text layer (scanned images?)")
            for number, text in enumerate(pages, start=1):
                parts = documents.passages(text) if len(text) >= 40 else []
                con.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)",
                                [(r["id"], number, r.get("language", ""), r.get("organisation", ""), r.get("year", ""), r.get("title", ""), p) for p in parts])
                pages_done += bool(parts)
                count += len(parts)
            n_docs += 1
            n_passages += count
        except Skip as e:
            status, reason = "skipped", str(e)
            skipped.append((r["id"], r["file"], reason))
            log(f"  skipped: {r['id']} {r['file']}: {reason}")
        con.execute(f"INSERT INTO documents VALUES ({', '.join('?' * (len(DOC_COLUMNS) + 4))})",
                    [r.get(c, "") for c in DOC_COLUMNS] + [status, reason, pages_done, count])
    built = datetime.now(UTC).isoformat(timespec="seconds")
    meta = {"built_at": built, "manifest_fingerprint": manifest_fp, "files_fingerprint": files_fp, "manifest_file": manifest.name,
            "documents": n_docs, "skipped": len(skipped), "passages": n_passages, "tokenizer": documents.TOKENIZER,
            "index_format": documents.INDEX_FORMAT, "built_by_version": assistant_version()}
    con.executemany("INSERT INTO meta VALUES (?, ?)", [(k, str(v)) for k, v in meta.items()])
    con.execute("INSERT INTO passages(passages) VALUES ('optimize')")
    con.commit()
    con.close()
    try:
        os.replace(tmp, out)
    except PermissionError:
        raise SystemExit(f"Could not replace {out}: is the web app running? Stop it and build again. The new index is in {tmp}.") from None
    stats = {"built_at": built, "manifest_fingerprint": manifest_fp[:12], "documents": n_docs, "skipped": len(skipped), "passages": n_passages,
             "skipped_files": skipped, "size_mb": round(out.stat().st_size / 1e6, 1), "seconds": round(time.monotonic() - t0, 1), "up_to_date": False}
    log(f"Indexed {n_docs} documents, {n_passages} passages, skipped {len(skipped)}; {stats['size_mb']} MB in {stats['seconds']} s: {out}")
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", default=None, help="documents folder (default MDO_AGENT_DOCS, else documents/)")
    p.add_argument("--manifest", default=None, help="manifest (default: the documents folder's manifest.csv, else references/manifest.csv)")
    p.add_argument("--out", default=None, help="index file (default MDO_AGENT_DOCS_INDEX, else documents.sqlite in MDO_AGENT_DATA)")
    p.add_argument("--force", action="store_true", help="rebuild even if the index is up to date")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(a.docs) if a.docs else documents.docs_folder()
    if not (folder / "files").exists():
        print(f"No files/ folder in {folder}. Get the documents first: python fetch_documents.py (or set MDO_AGENT_DOCS).")
        return 1
    try:
        build(folder, Path(a.out) if a.out else documents.index_path(), Path(a.manifest) if a.manifest else None, a.force)
    except documents.DocumentError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
