from typing import Dict, Iterable, List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from pydantic import BaseModel


class ResumeChunk(BaseModel):
    candidate_id: str
    section: str
    chunk_index: int
    text: str
    metadata: Dict[str, str | int | float | list[str]] = {}


SECTION_ORDER = ["summary", "skills", "experience", "projects", "education", "certifications"]


def semantic_resume_chunks(
    candidate_id: str,
    sections: Dict[str, str],
    metadata: Dict[str, str | int | float | list[str]],
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> List[ResumeChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: List[ResumeChunk] = []
    for section in SECTION_ORDER:
        text = (sections or {}).get(section, "").strip()
        if not text:
            continue
        for index, chunk_text in enumerate(splitter.split_text(text)):
            chunks.append(
                ResumeChunk(
                    candidate_id=candidate_id,
                    section=section,
                    chunk_index=index,
                    text=chunk_text,
                    metadata={**metadata, "section": section},
                )
            )
    return chunks


def chunk_many(records: Iterable[dict]) -> List[ResumeChunk]:
    output: List[ResumeChunk] = []
    for record in records:
        output.extend(
            semantic_resume_chunks(
                candidate_id=record["candidate_id"],
                sections=record.get("sections") or {},
                metadata={
                    "skills": record.get("skills") or [],
                    "technologies": record.get("technologies") or [],
                    "years_experience": record.get("years_experience") or 0,
                    "role_category": record.get("role_category") or "Unknown",
                    "education": record.get("education") or "",
                    "certifications": record.get("certifications") or [],
                    "project_names": record.get("project_names") or [],
                    "company_names": record.get("company_names") or [],
                },
            )
        )
    return output
