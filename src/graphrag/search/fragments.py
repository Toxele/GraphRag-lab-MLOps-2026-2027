import re


def sentence_fragments(text: str) -> list[str]:
    fragments = []
    heading = ""
    for paragraph in re.split(r"\n+", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if (
            len(paragraph) <= 80
            and len(paragraph.split()) <= 8
            and not re.search(r"[.!?][\"'\u2019\u201d]*$", paragraph)
        ):
            heading = paragraph
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            fragments.append(f"{heading}: {sentence}" if heading else sentence)
    if not fragments and heading:
        fragments.append(heading)
    return fragments
