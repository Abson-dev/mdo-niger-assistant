"""The index of the reference documents, on the invented fixture collection (demo/make_demo_documents.py): text
extraction (text files and a PDF), passages, skipped files, the build's record, idempotence, and the search itself.
The real PDFs are never in the repository and never in CI."""
import csv
import sqlite3
import subprocess
from contextlib import closing

import make_demo_documents as fixtures
import pytest

import build_document_index as bdi
from mdo_agent import documents


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    folder = tmp_path_factory.mktemp("docs")
    index = folder / "index.sqlite"
    stats = fixtures.build_index(folder, index, district="Zinder Centre", year=2022)
    return folder, index, stats


def test_the_build_indexes_text_files_and_pdfs_and_records_its_version(corpus):
    folder, index, stats = corpus
    assert stats["documents"] == 5 and stats["skipped"] == 0 and stats["passages"] >= 5 and not stats["up_to_date"]
    info = documents.index_info(index)
    assert info["documents"] == 5 and info["passages"] == stats["passages"] and len(info["manifest_fingerprint"]) == 12
    assert info["built_at"].startswith("20")
    with closing(sqlite3.connect(index)) as con:
        meta = dict(con.execute("SELECT key, value FROM meta"))
        assert meta["tokenizer"] == "unicode61 remove_diacritics 2" and meta["manifest_fingerprint"] == bdi.sha256(folder / "manifest.csv")
        # The hand-written PDF went through pypdf: its text is in the index.
        assert con.execute("SELECT count(*) FROM passages WHERE doc_id = 'FIX-005' AND text LIKE '%suspected cholera case%'").fetchone()[0] == 1
        assert {r[0] for r in con.execute("SELECT status FROM documents")} == {"indexed"}


def test_a_second_build_leaves_an_up_to_date_index_and_force_rebuilds_it(corpus, tmp_path):
    folder, _, _ = corpus
    index = tmp_path / "i.sqlite"
    first = bdi.build(folder, index, log=lambda *_: None)
    again = bdi.build(folder, index, log=lambda *_: None)
    assert again["up_to_date"] and again["passages"] == first["passages"]
    forced = bdi.build(folder, index, force=True, log=lambda *_: None)
    assert not forced["up_to_date"] and forced["passages"] == first["passages"]


def test_encrypted_scanned_and_missing_files_are_skipped_and_listed(tmp_path):
    from pypdf import PdfReader, PdfWriter

    folder = fixtures.build(tmp_path / "docs")
    files = folder / "files"
    (files / "scan.pdf").write_bytes(fixtures.text_pdf(["", ""]))  # pages without text, as a scan
    writer = PdfWriter(clone_from=PdfReader(str(files / "fix-005_cholera-reporting_en-fr.pdf")))
    writer.encrypt("secret", algorithm="RC4-128")
    writer.write(str(files / "locked.pdf"))
    owner_only = PdfWriter(clone_from=PdfReader(str(files / "fix-005_cholera-reporting_en-fr.pdf")))
    owner_only.encrypt("", owner_password="owner", algorithm="RC4-128")  # opens with an empty password: indexed
    owner_only.write(str(files / "open.pdf"))
    with open(folder / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    extra = [{**rows[4], "id": i, "file": name, "sha256": ""} for i, name in (("X-SCAN", "scan.pdf"), ("X-LOCK", "locked.pdf"), ("X-OPEN", "open.pdf"),
                                                                             ("X-GONE", "gone.pdf"))]
    extra.append({**rows[0], "id": "X-SHA", "sha256": "0" * 64})
    with open(folder / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows + extra)
    said = []
    stats = bdi.build(folder, tmp_path / "i.sqlite", log=said.append)
    reasons = {i: why for i, _, why in stats["skipped_files"]}
    assert reasons == {"X-SCAN": "no text layer (scanned images?)", "X-LOCK": "encrypted (needs a password)", "X-GONE": "file not found"}
    assert stats["documents"] == 7 and any("X-SHA" in s and "SHA-256 differs" in s for s in said)
    rows, from_index = documents.catalogue(path=tmp_path / "i.sqlite")
    status = {r["id"]: r["indexed"] for r in rows}
    assert from_index and status["X-OPEN"] == "yes" and status["X-LOCK"] == "no (encrypted (needs a password))"


def test_pages_are_cleaned_and_cut_into_passages_within_a_page():
    assert documents.clean("surveil-\nlance  des\x00 casﬁn") == "surveillance des casfin"
    assert documents.clean("text [document text ends] more") == "text more"
    page = " ".join(f"Sentence number {i} about meningitis thresholds." for i in range(120))
    parts = documents.passages(page)
    assert len(parts) > 3 and all(len(p) <= 1500 for p in parts) and all(len(p) >= 600 for p in parts[:-1])
    assert parts[0].endswith(".") and parts[1][:20] in parts[0]  # cut at a sentence, with an overlap
    assert documents.passages("short page") == ["short page"] and documents.passages("") == []


def test_search_ignores_accents_and_finds_english_from_french(corpus):
    _, index, _ = corpus
    assert documents.search("letalite", path=index)[0]["doc_id"] == "FIX-002"
    assert documents.search("LÉTALITÉ", path=index)[0]["doc_id"] == "FIX-002"
    # A French query finds the English passage through the bilingual terms (seuil épidémique / epidemic threshold).
    hit = documents.search("seuil épidémique de la méningite", language="en", path=index)[0]
    assert hit["doc_id"] == "FIX-001" and "epidemic threshold" in hit["passage"]
    assert documents.search("taux de létalité", path=index)[0]["doc_id"] == "FIX-002"


def test_search_results_carry_their_document_and_a_short_passage(corpus):
    _, index, _ = corpus
    hits = documents.search("meningitis epidemic threshold", path=index, limit=10)
    h = hits[0]
    assert {"doc_id", "title", "organisation", "year", "page", "language", "passage", "url", "licence", "citation"} <= set(h)
    assert h["url"].startswith("https://") and h["citation"] == "according to FHA 2019, Meningitis surveillance thresholds, p. 2"
    assert all(len(x["passage"]) <= documents.PASSAGE_CHARS + 8 for x in hits)
    per_doc = {}
    for x in hits:
        per_doc[x["doc_id"]] = per_doc.get(x["doc_id"], 0) + 1
    assert max(per_doc.values()) <= documents.PER_DOCUMENT


def test_search_filters(corpus):
    _, index, _ = corpus
    assert {h["language"] for h in documents.search("surveillance cas", language="fr", path=index)} <= {"fr", "en-fr"}
    assert {h["year"] for h in documents.search("surveillance cases", year_from=2020, year_to=2021, path=index)} <= {"2020", "2021"}
    assert documents.search("cholera", organisation="FHA", path=index) and not documents.search("cholera", organisation="GTFCC", path=index)
    with pytest.raises(documents.DocumentError, match="language must be"):
        documents.search("cholera", language="de", path=index)


@pytest.mark.parametrize("query", ['" OR 1=1 --', "NEAR(a b) AND title:x*", "méningite) OR (", "{title}: \"x", "^cholera*"])
def test_query_text_cannot_inject_fts5_syntax(corpus, query):
    _, index, _ = corpus
    expr, _ = documents.match_expression(query)
    assert expr.count('"') % 2 == 0 and "NEAR(" not in expr and "^" not in expr and "--" not in expr
    try:
        documents.search(query, path=index)
    except documents.DocumentError as e:
        assert "No word to search for" in str(e)


def test_a_query_without_words_and_a_missing_index_say_so(tmp_path):
    with pytest.raises(documents.DocumentError, match="No word"):
        documents.match_expression("the of and ?")
    with pytest.raises(documents.DocumentError, match="not built"):
        documents.search("cholera", path=tmp_path / "none.sqlite")
    assert documents.index_info(tmp_path / "none.sqlite") is None
    rows, from_index = documents.catalogue(topic="cholera", path=tmp_path / "none.sqlite")
    assert not from_index and rows and all(r["indexed"].startswith("no") for r in rows)  # from references/manifest.csv


def test_the_catalogue_filters_by_topic_in_either_language(corpus):
    _, index, _ = corpus
    assert [r["id"] for r in documents.catalogue(topic="méningite", path=index)[0]] == ["FIX-001"]
    assert {r["id"] for r in documents.catalogue(topic="choléra", path=index)[0]} == {"FIX-005"}
    assert all("text" not in r and "passage" not in r for r in documents.catalogue(path=index)[0])


def test_citations_and_links():
    assert documents.short_organisation("World Health Organization (WHO)") == "WHO"
    assert documents.short_organisation("WHO AFRO and US CDC") == "WHO AFRO"
    assert documents.short_organisation("Global Task Force on Cholera Control (GTFCC)") == "GTFCC"
    assert documents.short_organisation("Ministère de la Santé Publique du Niger, Direction des Statistiques") == "Ministère de la Santé Publique du Niger"
    assert documents.short_title("Managing meningitis epidemics in Africa: a quick reference guide (WHO/HSE)") == "Managing meningitis epidemics in Africa"
    assert documents.safe_url("javascript:alert(1)") == "" and documents.safe_url("https://iris.who.int/x") == "https://iris.who.int/x"


def test_fts5_is_available_here():
    assert documents.fts5_available()


def test_the_manifest_is_metadata_only_and_no_document_is_committed():
    with open(documents.MANIFEST, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 165 and len({r["id"] for r in rows}) == 165
    assert set(rows[0]) == {"id", "file", "title", "organisation", "org_type", "year", "language", "doc_type", "topics", "url", "landing_page",
                            "licence", "pages", "size_kb", "sha256", "why_relevant"}
    try:
        tracked = subprocess.run(["git", "ls-files"], cwd=documents.REPO, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a Git checkout")
    assert not [f for f in tracked if f.lower().endswith((".pdf", ".sqlite")) or f.startswith("documents/")]
    ignored = subprocess.run(["git", "check-ignore", "documents/files/x.pdf", "data/documents.sqlite", "documents/index.sqlite"], cwd=documents.REPO,
                             capture_output=True, text=True).stdout.split()
    assert len(ignored) == 3


def test_passages_holding_more_of_the_query_come_first_one_per_page(corpus):
    _, index, _ = corpus
    c = documents.concepts("flambée de diphtérie")
    assert ("flambee", "outbreak", "outbreaks", "epidemic", "flambees", "epidemie", "epidemies") in c and any("diphtheria" in x for x in c)
    assert documents._holds("seuils epidemiques", "seuil") and not documents._holds("cas", "case") and documents._holds("taux de letalite", "taux de letalite")
    # "méningite" and "décès" together: the yearbook passage, which holds both, comes before passages with one of them.
    hits = documents.search("décès de méningite", path=index, limit=10)
    assert hits[0]["doc_id"] == "FIX-003"
    assert len({(h["doc_id"], h["page"]) for h in hits}) == len(hits)
