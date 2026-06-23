from src.translation.word_builder import WordBuilder


def feed(builder: WordBuilder, prediction: str, frames: int = 15) -> str:
    text = ""
    for _ in range(frames):
        text = builder.update(prediction)
    return text


def test_commits_stable_letters() -> None:
    builder = WordBuilder()

    assert feed(builder, "H") == "H"
    assert feed(builder, "nothing") == "H"
    assert feed(builder, "E") == "HE"


def test_does_not_duplicate_held_letter() -> None:
    builder = WordBuilder()

    assert feed(builder, "A") == "A"
    assert feed(builder, "A") == "A"


def test_repeated_letter_requires_release() -> None:
    builder = WordBuilder()

    assert feed(builder, "L") == "L"
    assert feed(builder, "nothing") == "L"
    assert feed(builder, "L") == "LL"


def test_space_and_delete_controls() -> None:
    builder = WordBuilder()

    assert feed(builder, "A") == "A"
    assert feed(builder, "nothing") == "A"
    assert feed(builder, "space") == "A "
    assert feed(builder, "nothing") == "A "
    assert feed(builder, "B") == "A B"
    assert feed(builder, "nothing") == "A B"
    assert feed(builder, "del") == "A "
