from io import BytesIO

import pytest
from pypdf import PdfWriter

from rageval.rag.ingest import IngestError, parse_document


def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    pdf, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(pdf)
    pdf += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return pdf + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % xref


def test_text_is_normalized():
    data = b"\xef\xbb\xbfone\r\ntwo\rthr\x00ee caf\xc3\xa9"
    assert parse_document("Notes.TXT", data) == "one\ntwo\nthree café"


def test_pdf_text_is_extracted():
    assert "Robots weigh 48 kg" in parse_document("sheet.pdf", make_pdf("Robots weigh 48 kg"))


def test_encrypted_pdf_is_refused():
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.encrypt("secret", algorithm="RC4-128")
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(IngestError, match="encrypted"):
        parse_document("a.pdf", buffer.getvalue())


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("a.docx", b"text", "Unsupported"),
        ("README", b"text", "Unsupported"),
        ("a.txt", b"caf\xe9", "UTF-8"),
        ("a.md", b" \r\n\x00", "no text"),
        ("a.txt", b"", "no text"),
        ("a.pdf", b"not a pdf", "cannot be read"),
        ("a.pdf", b"", "cannot be read"),
        ("a.pdf", make_pdf("x")[:120], "cannot be read"),
        ("a.pdf", make_pdf(""), "no text"),
    ],
)
def test_unusable_files_are_refused(filename, data, message):
    with pytest.raises(IngestError, match=message):
        parse_document(filename, data)
