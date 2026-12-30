import re
from pydantic import BaseModel

from ingestion.pdf_parser import ParsedPaper


class Section(BaseModel):
    title: str
    content: str
    page_range: list[int]


class SectionExtractor:
    """Extracts logical sections from a parsed research paper using common headers."""

    COMMON_HEADERS = [
        "Abstract",
        "Introduction",
        "Background",
        "Related Work",
        "Methodology",
        "Methods",
        "Proposed Approach",
        "Approach",
        "System Overview",
        "Model Architecture",
        "Training",
        "Experimental Setup",
        "Experiments",
        "Ablation Study",
        "Evaluation",
        "Results",
        "Discussion",
        "Limitations",
        "Ethical Considerations",
        "Conclusions",
        "Conclusion",
        "Acknowledgements",
        "Acknowledgments",
        "References",
        "Bibliography",
        "Appendix",
    ]

    def __init__(self) -> None:
        sorted_headers = sorted(self.COMMON_HEADERS, key=len, reverse=True)
        escaped = "|".join(re.escape(header) for header in sorted_headers)
        pattern = rf"^(?:(?:\d+\.?|[IVX]+\.)\s+)?({escaped})\s*:?\s*$"
        self.header_regex = re.compile(pattern, re.IGNORECASE | re.MULTILINE)

    @staticmethod
    def _pages_for_span(
        start: int,
        end: int,
        page_offsets: list[tuple[int, int, int]],
    ) -> list[int]:
        return [
            page_num
            for p_start, p_end, page_num in page_offsets
            if max(start, p_start) < min(end, p_end)
        ]

    def extract_sections(self, parsed_paper: ParsedPaper) -> list[Section]:
        if not parsed_paper.pages:
            return []

        parts: list[str] = []
        page_offsets: list[tuple[int, int, int]] = []
        current_offset = 0

        for page in parsed_paper.pages:
            page_text = f"{page.text}\n"
            parts.append(page_text)
            page_offsets.append(
                (current_offset, current_offset + len(page_text), page.page_number)
            )
            current_offset += len(page_text)

        full_text = "".join(parts)
        matches = list(self.header_regex.finditer(full_text))

        if not matches:
            return [
                Section(
                    title="Full Text",
                    content=full_text.strip(),
                    page_range=[p.page_number for p in parsed_paper.pages],
                )
            ]

        sections: list[Section] = []

        # Preserve any preamble (e.g., title, authors) before the first matched header.
        preamble_end = matches[0].start()
        preamble = full_text[:preamble_end].strip()
        if preamble:
            sections.append(
                Section(
                    title="Preamble",
                    content=preamble,
                    page_range=self._pages_for_span(0, preamble_end, page_offsets),
                )
            )

        for i, start_match in enumerate(matches):
            title = start_match.group(1).strip().title()
            start_pos = start_match.end()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
            content = full_text[start_pos:end_pos].strip()

            sections.append(
                Section(
                    title=title,
                    content=content,
                    page_range=self._pages_for_span(
                        start_match.start(), end_pos, page_offsets
                    ),
                )
            )

        return sections
