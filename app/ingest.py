"""Load the policy documents and split them into chunks.

How documents are split
-----------------------
Each policy is short (about 150-300 words) and is already organised into
numbered sections ("## 4. Accommodation"). One section is one topic, so we
use **one chunk per top-level section**. This keeps a rule and its
conditions together, and it gives us the section number the API contract
asks for in citations for free.

Inside each chunk we also keep the individual **lines** (each bullet point,
or each sentence of a paragraph). Claude cites lines by their id, and the
server copies the quote from the source line. That way every quote we
return is guaranteed to appear word for word in the policy file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# "## 4. Accommodation"  ->  number "4", title "Accommodation"
SECTION_HEADING = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")
# "# Business Travel Policy"
DOC_TITLE = re.compile(r"^#\s+(.+?)\s*$")
# Split a paragraph into sentences: after . ! or ? when a capital letter follows.
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


@dataclass
class Line:
    """One citable piece of text: a bullet point or one sentence."""

    line_id: str  # e.g. "04_business_travel_policy#4.L1"
    text: str  # cleaned text, used as the citation quote


@dataclass
class Chunk:
    """One top-level section of one policy document."""

    chunk_id: str  # e.g. "04_business_travel_policy#4"
    doc_id: str  # file name without .md, e.g. "04_business_travel_policy"
    doc_title: str  # e.g. "Business Travel Policy"
    section: str  # top-level section number as a string, e.g. "4"
    section_title: str  # e.g. "Accommodation"
    lines: list[Line] = field(default_factory=list)

    @property
    def body(self) -> str:
        """The section text, one line per bullet or sentence."""
        return "\n".join(line.text for line in self.lines)

    @property
    def search_text(self) -> str:
        """Text used for BM25 and embeddings.

        We put the document title and section title in front of the body.
        Many policies repeat words like "days" or "approval", so the titles
        help the retrievers tell, say, sick leave apart from annual leave.
        """
        return f"{self.doc_title} - {self.section_title}\n{self.body}"


def clean_markdown(text: str) -> str:
    """Remove bold markers and a leading bullet dash, keep everything else.

    The API contract says Markdown symbols are ignored when quotes are
    checked, so removing ** keeps quotes readable without breaking the check.
    """
    text = text.strip()
    if text.startswith("- "):
        text = text[2:]
    text = text.replace("**", "")
    return re.sub(r"\s+", " ", text).strip()


def split_into_lines(raw_lines: list[str]) -> list[str]:
    """Turn a section's raw markdown lines into citable lines.

    Bullets stay as one line each. Paragraphs are split into sentences.
    """
    result: list[str] = []
    for raw in raw_lines:
        raw = raw.strip()
        if not raw:
            continue
        if raw.startswith("- "):
            result.append(clean_markdown(raw))
        else:
            for sentence in SENTENCE_SPLIT.split(raw):
                cleaned = clean_markdown(sentence)
                if cleaned:
                    result.append(cleaned)
    return result


def parse_policy(path: Path) -> list[Chunk]:
    """Parse one policy markdown file into section chunks."""
    doc_id = path.stem
    doc_title = doc_id
    chunks: list[Chunk] = []

    current_section: tuple[str, str] | None = None
    current_raw: list[str] = []

    def flush() -> None:
        # Save the section we were collecting, if any.
        if current_section is None:
            return
        number, title = current_section
        chunk = Chunk(
            chunk_id=f"{doc_id}#{number}",
            doc_id=doc_id,
            doc_title=doc_title,
            section=number,
            section_title=title,
        )
        for i, text in enumerate(split_into_lines(current_raw), start=1):
            chunk.lines.append(Line(line_id=f"{chunk.chunk_id}.L{i}", text=text))
        if chunk.lines:
            chunks.append(chunk)

    for raw in path.read_text(encoding="utf-8").splitlines():
        heading = SECTION_HEADING.match(raw)
        title = DOC_TITLE.match(raw)
        if heading:
            flush()
            current_section = (heading.group(1), heading.group(2))
            current_raw = []
        elif title and current_section is None:
            doc_title = title.group(1)
        elif current_section is not None:
            current_raw.append(raw)
        # Lines before the first section (the "fictional document" note and
        # the version/owner line) are not policy content, so we skip them.
    flush()
    return chunks


def load_chunks(policy_dir: Path) -> list[Chunk]:
    """Load every .md file in the folder, in file-name order."""
    files = sorted(policy_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md policy files found in {policy_dir}")
    chunks: list[Chunk] = []
    for path in files:
        chunks.extend(parse_policy(path))
    return chunks


if __name__ == "__main__":
    # Quick look at the chunks: python -m app.ingest
    from app.config import POLICY_DIR

    all_chunks = load_chunks(POLICY_DIR)
    print(f"{len(all_chunks)} chunks")
    for c in all_chunks:
        print(f"\n[{c.chunk_id}] {c.doc_title} - {c.section_title}")
        for line in c.lines:
            print(f"   {line.line_id}: {line.text}")
