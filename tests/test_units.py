from app.services.chunking import chunk_pages, split_table, split_text
from app.services.doc_types import classify
from app.services.extraction import coerce, verify
from app.services.parsing import ParsedPage, parse_pdf, strip_repeated_blocks


def test_chunks_never_cross_pages_and_keep_page_numbers():
    pages = [ParsedPage(1, ["alpha " * 300]), ParsedPage(2, ["beta " * 300])]
    chunks = chunk_pages(pages, 500, 50)
    assert {c.page for c in chunks} == {1, 2}
    assert all(("alpha" in c.text) == (c.page == 1) for c in chunks)


def test_table_split_repeats_header():
    tbl = "| a | b |\n|---|---|\n" + "\n".join(f"| r{i} | v{i} |" for i in range(80))
    parts = split_table(tbl, 300)
    assert len(parts) > 1 and all(p.startswith("| a | b |") for p in parts)


def test_split_text_handles_giant_unbroken_string():
    assert all(len(c) <= 700 for c in split_text("x" * 5000, 500, 50))


def test_repeated_header_footer_removed():
    pages = [ParsedPage(i, ["Confidential memo", "Notes", f"Page {i} of 4"], edges=[True, False, True]) for i in range(1, 5)]
    strip_repeated_blocks(pages)
    # margin header/footer removed; a short repeated BODY block ("Notes") is preserved
    assert all(p.blocks == ["Notes"] for p in pages)


def test_parse_sample_pdf_tables_and_pages():
    pages = parse_pdf(open("samples/A_claim_CLM-77821.pdf", "rb").read())
    assert [p.number for p in pages] == [1, 2, 3]
    assert "97110" in pages[1].tables[0] and "CLM-77821" in pages[0].text
    assert not any("Confidential" in b for p in pages for b in p.blocks)   # header stripped


def test_classifier():
    assert classify("Invoice number 1. Bill to X. Amount due 5. Subtotal 4") == "invoice"
    assert classify("nothing special here") == "generic"


def test_coercion():
    assert coerce("$1,250.50", {"type": "number"}) == 1250.5
    assert coerce("March 3, 2026", {"type": "date"}) == "2026-03-03"
    assert coerce("a", {"type": "list[string]"}) == ["a"]
    assert coerce(None, {"type": "string"}) is None


def test_verify_finds_page_and_flags_hallucination():
    pages = {1: "Invoice INV-9 total 853.20 USD", 2: "Payment terms Net 30"}
    assert verify(853.2, "total 853.20 USD", 2, pages) == (True, 1)       # corrects wrong page
    assert verify("Net 30", "", None, pages) == (True, 2)                   # value-only fallback
    assert verify("ACME-000", "ACME-000 appears here", 1, pages)[0] is False  # hallucination
