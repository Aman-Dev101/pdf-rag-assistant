"""Sample papers: download from arXiv and index them, so a fresh deployment has data to demo."""
from __future__ import annotations

import argparse
import tempfile
import urllib.request
from pathlib import Path

from rag.embeddings import Embedder
from rag.service import RagService

SAMPLE_PAPERS = {
    "attention.pdf": "1706.03762",
    "bert.pdf": "1810.04805",
    "rag.pdf": "2005.11401",
    "lora.pdf": "2106.09685",
    "dpr.pdf": "2004.04906",
}


def download(arxiv_id: str, dest: Path, timeout: int = 60) -> None:
    url = f"https://export.arxiv.org/pdf/{arxiv_id}"
    request = urllib.request.Request(url, headers={"User-Agent": "pdf-rag-assistant"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    if not data.startswith(b"%PDF-"):
        raise ValueError(f"{url} did not return a PDF")
    dest.write_bytes(data)


def build_sample_index(service: RagService, papers: dict[str, str] = SAMPLE_PAPERS) -> int:
    """Download and index the papers the service does not have yet. Returns chunks added."""
    have = set(service.documents())
    added = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, arxiv_id in papers.items():
            if name not in have:
                path = Path(tmp) / name
                download(arxiv_id, path)
                added += service.add_pdf(path)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and index the sample papers")
    parser.add_argument("--db", default="chroma_db")
    parser.add_argument("--collection", default="default")
    args = parser.parse_args()
    service = RagService(Embedder(), db_path=args.db, collection=args.collection)
    added = build_sample_index(service)
    print(f"Added {added} chunks. Documents: {', '.join(service.documents())}")


if __name__ == "__main__":
    main()