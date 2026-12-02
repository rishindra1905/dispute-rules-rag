"""Small text helpers shared by parsing, chunking, retrieval and evaluation."""

from __future__ import annotations

import hashlib
import re
from html.parser import HTMLParser

# Words that carry no meaning for retrieval. Kept short on purpose: words such as
# "not", "no" and "after" matter in dispute rules ("not received", "after cancellation").
STOPWORDS = frozenset(
    """a an and are as at be been by can could did didn do does doesn don for from get got had has
    have how i if in into is isn it its just me my of on or our s should so some someone t than
    that the their them then there these they this to up was we were what when where which who
    why will with would you your""".split()
)

# Keeps reason codes such as "13.1", "12.6.1", "4837" and API fields such as "due_by" as one token.
_TOKEN = re.compile(r"[a-z0-9]+(?:[._][a-z0-9]+)*")


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS] if drop_stopwords else tokens


def sha256(text: str) -> str:
    # Line endings are normalised so a checkout on Windows (CRLF) hashes the same as on Linux.
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`(\"])")


def split_sentences(text: str) -> list[str]:
    sentences = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        sentences.extend(s.strip() for s in _SENTENCE_END.split(paragraph) if s.strip())
    return sentences


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split a '---' header of 'key: value' lines from the body of a markdown file."""
    text = text.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        return {}, text
    header, _, body = text[4:].partition("\n---\n")
    meta = {}
    for line in header.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, body.lstrip("\n")


class _HtmlToMarkdown(HTMLParser):
    """Turn an HTML page into markdown-like text: headings become '#' lines, the rest plain text."""

    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg"}
    BLOCK = {"p", "div", "br", "tr", "li", "table", "section", "article", "ul", "ol"}
    HEADINGS = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "#### "}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.HEADINGS:
            self.parts.append("\n\n" + self.HEADINGS[tag])
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.HEADINGS:
            self.parts.append("\n\n")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_markdown(html: str) -> str:
    parser = _HtmlToMarkdown()
    parser.feed(html)
    text = "".join(parser.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?m)^ +", "", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def stem(token: str) -> str:
    """Crude prefix stemmer: 'cancel', 'canceled' and 'cancellation' all become 'cance'.

    Good enough to match word forms in a small rules corpus, and it keeps codes like '13.1' intact.
    """
    return token[:5] if token.isalpha() and len(token) > 5 else token


def analyze(text: str) -> list[str]:
    """Tokens used for BM25, the hashing embedder and the confidence score."""
    return [stem(t) for t in tokenize(text)]
