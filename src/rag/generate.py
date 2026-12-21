"""Generation: answer from retrieved chunks, with citations that code verifies."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

from rag.store import SearchResult

NOT_FOUND = "I couldn't find this in the document."

SYSTEM_PROMPT = (
    "You answer questions about a document using ONLY the numbered excerpts provided.\n"
    "Rules:\n"
    "1. Do not use outside knowledge.\n"
    "2. After every claim, cite the excerpt number in square brackets, like [1] or [2][3].\n"
    f"3. If the excerpts do not contain the answer, reply exactly: {NOT_FOUND}\n"
    "4. Be concise: 1-4 sentences unless the question needs more.\n"
    "5. Excerpts come from PDF extraction and may contain noise "
    "(figure captions, table fragments). Ignore the noise."
)


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


@dataclass(frozen=True)
class Citation:
    number: int
    doc_name: str
    page_number: int
    snippet: str


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]
    grounded: bool  # True if the answer has a verifiable citation (or is "not found")


class OpenAICompatLLM:
    """Any chat API that speaks the OpenAI format: Groq, Gemini, OpenRouter, Ollama..."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.1,
    ) -> None:
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.base_url = base_url or os.environ.get("LLM_BASE_URL")
        self.model = model or os.environ.get("LLM_MODEL")
        settings = (
            ("LLM_API_KEY", self.api_key),
            ("LLM_BASE_URL", self.base_url),
            ("LLM_MODEL", self.model),
        )
        missing = [name for name, value in settings if not value]
        if missing:
            raise RuntimeError(
                f"Missing settings: {', '.join(missing)}. Put them in a .env file (see .env.example)."
            )
        from openai import OpenAI

        self.temperature = temperature
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""


def build_context(results: list[SearchResult]) -> str:
    blocks = [
        f"[{i}] ({r.chunk.doc_name}, p. {r.chunk.page_number})\n{r.chunk.text}"
        for i, r in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


_BRACKET_FIXES = str.maketrans({"【": "[", "】": "]", "［": "[", "］": "]"})


def normalize_citation_brackets(text: str) -> str:
    """Some models write 【2】 or ［2］ instead of [2]; convert them."""
    return text.translate(_BRACKET_FIXES)


def extract_citation_numbers(text: str, max_number: int) -> list[int]:
    """Find [1], [2][3], [1, 3] and [2†L5-L9] style citations; ignore numbers that don't exist."""
    numbers: list[int] = []
    pattern = r"\[(\d+(?:\s*,\s*\d+)*)(?:†[^\]]*)?\]"
    for group in re.findall(pattern, normalize_citation_brackets(text)):
        for part in group.split(","):
            n = int(part)
            if 1 <= n <= max_number and n not in numbers:
                numbers.append(n)
    return numbers

def answer_question(question: str, results: list[SearchResult], llm: LLM) -> Answer:
    if not results:
        return Answer(NOT_FOUND, [], grounded=True)

    user = f"Excerpts:\n\n{build_context(results)}\n\nQuestion: {question}"
    text = normalize_citation_brackets(llm.complete(SYSTEM_PROMPT, user).strip())
    if NOT_FOUND in text:
        return Answer(NOT_FOUND, [], grounded=True)

    citations = []
    for n in extract_citation_numbers(text, len(results)):
        chunk = results[n - 1].chunk
        citations.append(Citation(n, chunk.doc_name, chunk.page_number, chunk.text))
    return Answer(text, citations, grounded=bool(citations))