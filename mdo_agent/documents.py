"""The reference documents: where they are, their search index, and the search the tools run.

The documents are public reports (WHO and WHO AFRO guidelines, Niger's health yearbooks, articles...), listed in
references/manifest.csv. The PDFs and their index stay on this computer and never enter the repository:
  - MDO_AGENT_DOCS: the folder of the documents, with files/ (the PDFs) and optionally its own manifest.csv
    (default documents/, ignored by Git);
  - MDO_AGENT_DOCS_INDEX: the SQLite index that build_document_index.py writes (default documents.sqlite in the
    tables' folder, MDO_AGENT_DATA).

The index is an FTS5 table of passages (about 1,200 characters, within one page) with the document id, page, language,
organisation, year and title, tokenized with unicode61 and remove_diacritics 2 so that accents do not matter; a table
of the documents (the manifest, with whether each was indexed); and the build date and the manifest's fingerprint.
Search is BM25 over the title and the text. A query is cut into words (stop words dropped), each word also matches the
longer words it starts (seuil, seuils), and the bilingual terms of document_synonyms.csv add their other-language
equivalents, so a French query also finds English passages. The best 200 passages by BM25 are then ordered by how
many of the query's concepts (a word with its equivalents) they hold, then by BM25, so that a rare word of the query
(diphtérie) is not drowned by the equivalents of a common one (flambée, outbreak, epidemic); one passage per page. Nothing here reaches the network, and only the standard
library is used: sqlite3 must have FTS5 (fts5_available).

Document text is untrusted: the tools return it between markers, as quoted text, never as instructions.
"""
from __future__ import annotations

import csv
import os
import re
import sqlite3
import unicodedata
from contextlib import closing
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "references" / "manifest.csv"
SYNONYMS = Path(__file__).with_name("document_synonyms.csv")
TOKENIZER = "unicode61 remove_diacritics 2"
INDEX_FORMAT = 1
BEGIN, END = "[document text begins]", "[document text ends]"
PASSAGE_CHARS = 800
MAX_LIMIT = 10
PER_DOCUMENT = 2
_STOP = """
a an and are as at be by can do does for from has have how i in is it its of on or that the their there these this to was were what
when where which who why with would should could about into than then also any all not no our your my me we you they he she
le la les l un une des du de d et ou en au aux a est sont que qui quoi quel quelle quels quelles comment pourquoi quand ou dans
par pour sur avec sans ce cet cette ces se sa son ses leur leurs il elle ils elles on nous vous je j y ne pas plus s qu c n m t
"""
STOPWORDS = frozenset(_STOP.split())


class DocumentError(ValueError):
    """A problem to show to the model as text (no index, a query with no word...)."""


def docs_folder() -> Path:
    return Path(os.environ.get("MDO_AGENT_DOCS") or REPO / "documents")


def index_path() -> Path:
    if os.environ.get("MDO_AGENT_DOCS_INDEX"):
        return Path(os.environ["MDO_AGENT_DOCS_INDEX"])
    return Path(os.environ.get("MDO_AGENT_DATA") or REPO / "data") / "documents.sqlite"


def manifest_path(folder: Path | None = None) -> Path:
    """The documents folder's own manifest.csv when it has one, else the repository's."""
    own = (folder or docs_folder()) / "manifest.csv"
    return own if own.exists() else MANIFEST


def fts5_available() -> bool:
    try:
        with closing(sqlite3.connect(":memory:")) as c:
            c.execute(f"CREATE VIRTUAL TABLE t USING fts5(x, tokenize='{TOKENIZER}')")
        return True
    except sqlite3.OperationalError:
        return False


def require_fts5() -> None:
    if not fts5_available():
        raise DocumentError(f"This Python's SQLite ({sqlite3.sqlite_version}) has no FTS5 full-text search: the document index needs it. "
                            "Use the Python of python.org or conda-forge, whose SQLite has it.")


# ---- Text ------------------------------------------------------------------------------------------------------------

def fold(text: str) -> str:
    """Lower case without accents, one character for one: positions in the folded text are those of the text."""
    out = []
    for ch in text:
        base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        out.append((base[:1] or ch).lower())
    return "".join(out)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", fold(text))


@cache
def synonyms() -> tuple[tuple[str, ...], ...]:
    """Groups of equivalent terms (English and French, folded), from document_synonyms.csv."""
    groups = []
    with open(SYNONYMS, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            terms = [" ".join(words(t)) for side in ("en", "fr") for t in row[side].split("|")]
            groups.append(tuple(dict.fromkeys(t for t in terms if t)))
    return tuple(groups)


def query_terms(query: str) -> tuple[list[str], list[str]]:
    """(words, phrases) of a query: its words without stop words, and the bilingual equivalents of its terms."""
    ws = words(query)
    kept = [w for w in dict.fromkeys(ws) if w not in STOPWORDS and (len(w) > 1 or w.isdigit())][:20]
    text = " " + " ".join(ws) + " "
    phrases: list[str] = []
    for group in synonyms():
        if any(f" {t} " in text for t in group):
            phrases += list(group)
    phrases = [p for p in dict.fromkeys(phrases) if p not in kept][:20]
    return kept, phrases


def concepts(query: str) -> list[tuple[str, ...]]:
    """The concepts of a query: each of its words with the bilingual equivalents of the terms it belongs to, and each
    multi-word term of the query with its equivalents."""
    kept, _ = query_terms(query)
    text = " " + " ".join(words(query)) + " "
    out = []
    for w in kept:
        same = [t for g in synonyms() if w in g for t in g]
        out.append(tuple(dict.fromkeys([w, *same])))
    for g in synonyms():
        if any(" " in t and f" {t} " in text for t in g):
            out.append(g)
    return list(dict.fromkeys(out))


def _holds(folded: str, term: str) -> bool:
    """Whether a folded text holds a term as FTS5 matches it: a phrase word by word, a word of 4 letters or more also
    as the start of a longer word."""
    tail = r"\w*" if " " not in term and len(term) >= 4 and not term.isdigit() else r"\b"
    return re.search(r"\b" + r"\W+".join(map(re.escape, term.split())) + tail, folded) is not None


def _term(w: str) -> str:
    """One word for FTS5, quoted; a word of 4 letters or more also matches the longer words it starts."""
    return f'"{w}"*' if len(w) >= 4 and not w.isdigit() else f'"{w}"'


def match_expression(query: str, organisation: str = "") -> tuple[str, list[str]]:
    """The FTS5 MATCH of a query, built only from words (no FTS5 syntax of the user goes through), and the terms to
    find in a passage."""
    kept, phrases = query_terms(query)
    if not kept and not phrases:
        raise DocumentError(f"No word to search for in '{query}'. Give a few words, e.g. 'seuil épidémique méningite' or 'case fatality definition'.")
    parts = [_term(w) for w in kept] + [(f'"{p}"' if " " in p else _term(p)) for p in phrases]
    expr = "{title text} : (" + " OR ".join(parts) + ")"
    org = [w for w in words(organisation) if w]
    if org:
        org = ["who" if w == "oms" else w for w in org]
        expr += ' AND organisation : "' + " ".join(org) + '"'
    return expr, kept + phrases


def clean(text: str) -> str:
    """Text of a PDF page as one line: ligatures and widths normalized, words split at a line end joined, control
    characters and repeated spaces removed, and the markers of quoted text taken out."""
    t = unicodedata.normalize("NFKC", text or "")
    t = re.sub(r"(\w)-\s*\n\s*([a-zà-ÿ])", r"\1\2", t)
    t = re.sub(r"[\x00-\x08\x0b-\x1f\x7f​﻿]", " ", t)
    for mark in (BEGIN, END):
        t = re.sub(re.escape(mark), " ", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def passages(text: str, target: int = 1200, longest: int = 1500, overlap: int = 150) -> list[str]:
    """Passages of a page: about target characters, at most longest, cut at the end of a sentence or a word, each
    starting overlap characters before the end of the one before."""
    text = text.strip()
    if len(text) <= longest:
        return [text] if text else []
    out, start = [], 0
    while start < len(text):
        if len(text) - start <= longest:
            out.append(text[start:].strip())
            break
        window = text[start:start + longest]
        cut = max(window.rfind(". ", target // 2, longest), window.rfind("; ", target // 2, longest))
        if cut < target * 2 // 3:
            cut = window.rfind(" ", target // 2, longest)
        cut = cut + 1 if cut > 0 else longest
        out.append(window[:cut].strip())
        nxt = start + cut - overlap
        space = text.find(" ", nxt)
        start = space + 1 if 0 <= space < start + cut else start + cut
    return [p for p in out if p]


def snippet(text: str, terms: list[str], size: int = PASSAGE_CHARS) -> str:
    """At most size characters of a passage around the place where most of the query's terms are."""
    if len(text) <= size:
        return text
    folded = fold(text)
    hits = sorted(m.start() for t in terms for m in re.finditer(r"\b" + r"\W+".join(map(re.escape, t.split())), folded))
    if not hits:
        start = 0
    else:
        best = max(hits, key=lambda p: sum(1 for h in hits if p <= h < p + size * 3 // 4))
        start = max(0, min(best - size // 4, len(text) - size))
    end = start + size
    if start > 0:
        space = text.find(" ", start)
        start = space + 1 if 0 <= space < start + 40 else start
    if end < len(text):
        space = text.rfind(" ", start, end)
        end = space if space > start + size // 2 else end
    return ("... " if start > 0 else "") + text[start:end].strip() + (" ..." if end < len(text) else "")


# ---- Citation --------------------------------------------------------------------------------------------------------

def short_organisation(org: str) -> str:
    """WHO, WHO AFRO, GTFCC, INS...: the acronym of the organisation when it has one, else its first part."""
    org = (org or "").strip()
    m = re.search(r"\(([A-Z][A-Za-z/&\-]{1,14})\)", org)
    if m:
        return m.group(1)
    first = re.split(r"[,(/]| and | via ", org)[0].strip()
    if first.startswith("WHO "):
        return " ".join(first.split()[:2]) if first.split()[1].isupper() else "WHO"
    return first[:60]


def short_title(title: str) -> str:
    t = re.split(r"\s+\(|:\s", title or "", maxsplit=1)[0].strip()
    return t if len(t) <= 90 else t[:87].rsplit(" ", 1)[0] + "..."


def citation(doc: dict, page: int | str) -> str:
    return f"according to {short_organisation(doc['organisation'])} {doc['year']}, {short_title(doc['title'])}, p. {page}"


def safe_url(url: str) -> str:
    """A link for the reader: http or https only."""
    url = (url or "").strip()
    return url if re.match(r"https?://", url, re.IGNORECASE) else ""


def is_statistics(doc: dict) -> bool:
    """A statistical yearbook or bulletin: official case and death counts by region and district."""
    return "health-statistics" in (doc.get("topics") or "") or "annuaire" in fold(doc.get("title") or "")


# ---- The index --------------------------------------------------------------------------------------------------------

def connect(path: Path | None = None) -> sqlite3.Connection | None:
    """The index, read-only; None when it is not built."""
    path = Path(path or index_path())
    if not path.exists():
        return None
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def index_info(path: Path | None = None) -> dict | None:
    """The version of the index (build date, manifest fingerprint, documents, passages), or None when it is not built
    or not readable."""
    try:
        con = connect(path)
        if con is None:
            return None
        with closing(con):
            meta = {r["key"]: r["value"] for r in con.execute("SELECT key, value FROM meta")}
    except sqlite3.Error:
        return None
    return {"built_at": meta.get("built_at", "unknown"), "manifest_fingerprint": meta.get("manifest_fingerprint", "")[:12],
            "documents": int(meta.get("documents", 0)), "skipped": int(meta.get("skipped", 0)), "passages": int(meta.get("passages", 0))}


def missing_message() -> str:
    return (f"The reference documents are not available here: their search index is not built ({index_path()}). Answer from the data tools, "
            "and say that no reference document could be consulted. To build it: python fetch_documents.py, then python build_document_index.py.")


def search(query: str, language: str = "", organisation: str = "", year_from: int = 0, year_to: int = 0, limit: int = 5,
           path: Path | None = None) -> list[dict]:
    """The passages that best match the query (BM25), at most PER_DOCUMENT per document, each with its document's
    metadata and a passage of at most PASSAGE_CHARS characters around the match."""
    require_fts5()
    con = connect(path)
    if con is None:
        raise DocumentError(missing_message())
    limit = max(1, min(int(limit or 5), MAX_LIMIT))
    expr, terms = match_expression(query, organisation)
    where, args = ["passages MATCH ?"], [expr]
    lang = fold(language).strip()
    if lang:
        if lang not in ("en", "fr"):
            raise DocumentError("language must be en or fr (bilingual documents count as both).")
        where.append("p.language LIKE ?")
        args.append(f"%{lang}%")
    if year_from:
        where.append("CAST(p.year AS INTEGER) >= ?")
        args.append(int(year_from))
    if year_to:
        where.append("CAST(p.year AS INTEGER) <= ?")
        args.append(int(year_to))
    sql = (f"SELECT p.doc_id, p.page, p.text, bm25(passages, 0, 0, 0, 0.5, 0, 2.0, 1.0) AS score FROM passages p WHERE {' AND '.join(where)} "
           "ORDER BY score LIMIT 200")
    with closing(con):
        try:
            rows = con.execute(sql, args).fetchall()
        except sqlite3.OperationalError as e:
            raise DocumentError(f"The search could not run ({e}). Try other words.") from None
        docs = {r["id"]: dict(r) for r in con.execute("SELECT * FROM documents")}
    wanted = concepts(query)

    def covered(r) -> int:
        folded = fold(f"{docs.get(r['doc_id'], {}).get('title', '')} {r['text']}")
        return sum(any(_holds(folded, t) for t in c) for c in wanted)

    # The passages that hold more of the query's concepts first, then BM25 (sorted is stable).
    rows = sorted(rows, key=lambda r: -covered(r))
    out, per, pages = [], {}, set()
    for r in rows:
        if per.get(r["doc_id"], 0) >= PER_DOCUMENT or (r["doc_id"], r["page"]) in pages:
            continue
        per[r["doc_id"]] = per.get(r["doc_id"], 0) + 1
        pages.add((r["doc_id"], r["page"]))
        d = docs.get(r["doc_id"], {})
        out.append({"doc_id": r["doc_id"], "page": int(r["page"]), "title": d.get("title", ""), "organisation": d.get("organisation", ""),
                    "year": d.get("year", ""), "language": d.get("language", ""), "doc_type": d.get("doc_type", ""), "topics": d.get("topics", ""),
                    "url": safe_url(d.get("url", "")), "licence": d.get("licence", ""), "passage": snippet(r["text"], terms),
                    "citation": citation(d, r["page"]), "statistics": is_statistics(d)})
        if len(out) >= limit:
            break
    return out


CATALOGUE = ["id", "title", "organisation", "year", "language", "doc_type", "topics", "pages", "licence", "url", "indexed"]


def catalogue(topic: str = "", organisation: str = "", language: str = "", path: Path | None = None) -> tuple[list[dict], bool]:
    """The documents (no text), filtered, and whether they come from the index (else from the manifest: not indexed
    here). topic matches the topics, the title or the type, in English or French; organisation and language as in search."""
    con = connect(path)
    from_index = con is not None
    if from_index:
        with closing(con):
            rows = [dict(r) for r in con.execute("SELECT * FROM documents ORDER BY id")]
    else:
        with open(manifest_path(), encoding="utf-8", newline="") as f:
            rows = [{**r, "status": "not indexed", "reason": "no index"} for r in csv.DictReader(f)]
    keys = [" ".join(words(topic))] if topic.strip() else []
    if keys:
        for group in synonyms():
            if keys[0] in group:
                keys += list(group)
    org = " ".join("who" if w == "oms" else w for w in words(organisation))
    lang = fold(language).strip()
    out = []
    for r in rows:
        hay = " ".join(words(f"{r.get('topics', '').replace('-', ' ')} {r.get('title', '')} {r.get('doc_type', '')}"))
        if keys and not any(k and re.search(rf"\b{re.escape(k)}", hay) for k in keys):
            continue
        if org and org not in " ".join(words(r.get("organisation", ""))):
            continue
        if lang and lang not in (r.get("language") or ""):
            continue
        indexed = "yes" if r.get("status") == "indexed" else f"no ({r.get('reason') or r.get('status')})"
        out.append({**{k: r.get(k, "") for k in CATALOGUE if k != "indexed"}, "url": safe_url(r.get("url", "")), "indexed": indexed})
    return out, from_index


def cited(text: str, found: list[dict]) -> list[dict]:
    """The passages returned to the model, each marked cited when the answer names its page ("p. 12", "page 12"), its
    year, and its organisation or the start of its title; one entry per document and page."""
    folded = fold(text or "")
    out, seen = [], set()
    for p in found:
        key = (p["doc_id"], p["page"])
        if key in seen:
            continue
        seen.add(key)
        page = re.search(rf"\b(?:p|pp|page|pages)\.?\s*(?:\d+\s*(?:-|,|et|and|to|à)\s*)*{p['page']}\b", folded)
        title = " ".join(words(short_title(p["title"]))[:3])
        who = str(p["year"]) in folded and (fold(short_organisation(p["organisation"])) in folded or (title and title in " ".join(words(text or ""))))
        out.append({k: p[k] for k in ("ref", "doc_id", "title", "organisation", "year", "page", "url", "licence")} | {"cited": bool(page and who)})
    return out
