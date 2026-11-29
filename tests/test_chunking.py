from __future__ import annotations

import pytest

from docs_assistant.chunking import split_into_chunks


def test_short_text_stays_in_one_chunk() -> None:
    assert split_into_chunks("One short paragraph.") == ["One short paragraph."]


def test_empty_text_gives_no_chunks() -> None:
    assert split_into_chunks("  \n\n  ") == []


def test_paragraphs_are_packed_together_up_to_the_limit() -> None:
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."

    assert split_into_chunks(text, max_chars=40, overlap=0) == [
        "First paragraph.\n\nSecond paragraph.",
        "Third paragraph.",
    ]


def test_no_chunk_is_longer_than_the_limit() -> None:
    paragraph = " ".join(f"Sentence number {n} talks about the vacation policy." for n in range(40))
    text = f"{paragraph}\n\n{paragraph}"

    chunks = split_into_chunks(text, max_chars=200, overlap=50)

    assert len(chunks) > 5
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_a_long_paragraph_is_split_at_sentence_boundaries() -> None:
    text = "Alpha is the first sentence. Beta is the second sentence. Gamma is the third one."

    chunks = split_into_chunks(text, max_chars=60, overlap=0)

    assert chunks == [
        "Alpha is the first sentence. Beta is the second sentence.",
        "Gamma is the third one.",
    ]


def test_chunks_overlap_so_facts_on_a_boundary_survive() -> None:
    text = "The office is in Baku.\n\nThe working day starts at ten.\n\nLunch is at one."

    chunks = split_into_chunks(text, max_chars=55, overlap=25)

    assert len(chunks) >= 2
    # The second chunk starts with the end of the first one.
    assert chunks[1].split("\n\n")[0] in chunks[0]


def test_a_sentence_longer_than_the_limit_is_cut_hard() -> None:
    chunks = split_into_chunks("x" * 250, max_chars=100, overlap=0)

    assert [len(chunk) for chunk in chunks] == [100, 100, 50]


@pytest.mark.parametrize(("max_chars", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_sizes_are_rejected(max_chars: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_into_chunks("text", max_chars=max_chars, overlap=overlap)
