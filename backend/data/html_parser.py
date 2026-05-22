import re
from dataclasses import dataclass, field
from typing import Dict, Iterable

from bs4 import BeautifulSoup, FeatureNotFound


SECTION_ALIASES = {
    "summary": ["summary", "profile", "objective", "about"],
    "skills": ["skills", "technical skills", "competencies", "technologies"],
    "experience": ["experience", "work experience", "employment", "professional experience"],
    "education": ["education", "academic", "academics"],
    "projects": ["projects", "project experience"],
    "certifications": ["certifications", "certificates", "licenses"],
}


@dataclass
class ParsedResume:
    clean_text: str
    sections: Dict[str, str] = field(default_factory=dict)
    is_malformed: bool = False


def _normalize_line(line: str) -> str:
    line = re.sub(r"\s+", " ", line)
    return line.strip(" \t\r\n:-|")


def _looks_like_heading(line: str) -> str | None:
    canonical = re.sub(r"[^a-zA-Z ]", "", line).lower().strip()
    for section, aliases in SECTION_ALIASES.items():
        if canonical in aliases:
            return section
    return None


def _iter_text_blocks(soup: BeautifulSoup) -> Iterable[str]:
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    for node in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "div", "span"]):
        text = _normalize_line(node.get_text(" ", strip=True))
        if text:
            yield text


def parse_html_resume(html: str | None) -> ParsedResume:
    if not html or not str(html).strip():
        return ParsedResume(clean_text="", sections={}, is_malformed=True)

    raw = str(html)
    malformed = raw.count("<") != raw.count(">") or bool(
        re.search(r"<(p|li|div|span|td|tr|h[1-6])\b[^>]*>(?:(?!</\1>).)*<(?:h[1-6]|/body|/html)", raw, re.I | re.S)
    )
    try:
        soup = BeautifulSoup(raw, "html5lib")
    except FeatureNotFound:
        try:
            soup = BeautifulSoup(raw, "lxml")
        except FeatureNotFound:
            soup = BeautifulSoup(raw, "html.parser")
    blocks = list(dict.fromkeys(_iter_text_blocks(soup)))
    clean_text = "\n".join(blocks)
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text).strip()

    sections: Dict[str, list[str]] = {name: [] for name in SECTION_ALIASES}
    current = "summary"
    for line in blocks:
        heading = _looks_like_heading(line)
        if heading:
            current = heading
            continue
        sections.setdefault(current, []).append(line)

    compact_sections = {
        section: "\n".join(lines).strip()
        for section, lines in sections.items()
        if "\n".join(lines).strip()
    }
    return ParsedResume(clean_text=clean_text, sections=compact_sections, is_malformed=malformed)
