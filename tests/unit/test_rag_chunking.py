import random
from pathlib import Path

import pytest

from rageval.contracts import ChunkingConfig, Document
from rageval.rag.chunking import chunk_document

SAMPLES = Path(__file__).parents[2] / "data" / "sample" / "documents"
_random = random.Random(7)
TEXTS = {
    "sample": (SAMPLES / "leave-policy.md").read_text(encoding="utf-8"),
    "unicode": "Zażółć gęślą jaźń. 日本語の文章です。 👩‍👩‍👧 emoji! Ça va? " * 20,
    "one long word": "x" * 1234,
    "long word in text": "Short start. " + "y" * 700 + " short end. " * 30,
    "whitespace runs": "a b.\n\n\n" + " " * 900 + "c d.\t\n" + "\n" * 400 + "e",
    "no punctuation": "word " * 500,
    "list": "Intro:\n- first item\n- second item\n1. one\n2. two\n" * 20,
    "tiny": "Hi.",
    "noise": "".join(_random.choice("ab. \n#é😀") for _ in range(3000)),
}
SIZES = [(100, 0), (100, 50), (101, 50), (333, 40), (8000, 4000)]


def chunk(text, strategy, size, overlap):
    config = ChunkingConfig(strategy=strategy, chunk_size=size, chunk_overlap=overlap)
    return chunk_document(Document(id="d", title="t", text=text), config)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
@pytest.mark.parametrize(("size", "overlap"), SIZES)
@pytest.mark.parametrize("text", TEXTS.values(), ids=TEXTS)
def test_invariants(text, strategy, size, overlap):
    chunks = chunk(text, strategy, size, overlap)
    covered = set()
    for position, c in enumerate(chunks):
        assert c.index == position
        assert c.text == text[c.start : c.end]
        assert c.text.strip()
        assert len(c.text) <= size
        covered.update(range(c.start, c.end))
    assert all(char.isspace() or i in covered for i, char in enumerate(text))
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert before.start < after.start and before.end < after.end
        assert before.end - after.start <= overlap


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_blank_text_gives_no_chunks(strategy):
    assert chunk(" \n" * 300, strategy, 100, 20) == []


def test_fixed_overlap_is_exact():
    chunks = chunk("x" * 1000, "fixed", 100, 30)
    assert all(a.end - b.start == 30 for a, b in zip(chunks, chunks[1:], strict=False))


def test_recursive_prefers_paragraphs_and_overlaps_whole_words():
    text = f"{'alpha ' * 12}\n\n{'beta ' * 40}"
    chunks = chunk(text, "recursive", 100, 20)
    assert chunks[0].text == ("alpha " * 12).strip()
    assert chunks[2].start < chunks[1].end
    assert {word for c in chunks for word in c.text.split()} == {"alpha", "beta"}


def test_sentences_stay_whole_and_repeat_as_overlap():
    text = " ".join(f"Sentence number {n} ends here." for n in range(20))
    chunks = chunk(text, "sentence", 100, 40)
    assert all(c.text.startswith("Sentence") and c.text.endswith("here.") for c in chunks)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:], strict=False))
