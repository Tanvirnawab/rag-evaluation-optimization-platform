import codecs
import zlib
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".txt", ".md", ".pdf"})
# pypdf lets plain Python errors escape when a file is malformed in a way it does not check for.
_PDF_ERRORS = (
    PyPdfError,
    ValueError,
    TypeError,
    AttributeError,
    LookupError,
    ArithmeticError,
    RecursionError,
    NotImplementedError,
    OSError,
    zlib.error,
)


class IngestError(ValueError):
    """The file cannot be used; the message can be shown to the user."""


def parse_document(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IngestError(f"Unsupported file type; use one of {', '.join(sorted(SUPPORTED_SUFFIXES))}")
    text = _pdf_text(data) if suffix == ".pdf" else _decode(data)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if not text.strip():
        raise IngestError("The file contains no text")
    return text


def _decode(data: bytes) -> str:
    try:
        return data.removeprefix(codecs.BOM_UTF8).decode("utf-8")
    except UnicodeDecodeError as error:
        raise IngestError(f"The file is not valid UTF-8 (byte {error.start})") from error


def _pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise IngestError("The PDF is encrypted")
        text = "\n\n".join(page.extract_text() for page in reader.pages)
    except IngestError:
        raise
    except _PDF_ERRORS as error:
        raise IngestError("The PDF cannot be read") from error
    # Broken font tables can yield lone surrogates, which neither PostgreSQL nor Qdrant can store.
    return text.encode("utf-8", "ignore").decode("utf-8")
