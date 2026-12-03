"""Experiment configuration + approximate model prices (USD per 1M tokens; edit if pricing changes)."""
from dataclasses import dataclass, asdict

GEN_MODEL = "gemini-3.5-flash-lite"   # answers questions
JUDGE_MODEL = "gemini-3.5-flash"     # different model family member -> less self-preference bias
EMBED_MODEL = "gemini-embedding-001"

PRICES = {  # (input, output) per 1M tokens - approximate public list prices, used for relative cost comparison
    # ASSUMPTION: placeholder list prices (verify at ai.google.dev/pricing); only relative cost matters for the comparison
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-embedding-001": (0.15, 0.0),
}


@dataclass(frozen=True)
class Config:
    name: str
    chunking: str = "fixed"      # "fixed" (sliding word window) | "section" (structure-aware)
    chunk_words: int = 1000      # fixed: window size; section: max words per chunk
    overlap_words: int = 200
    embed_dim: int = 768
    top_k: int = 4
    retrieval: str = "dense"     # "dense" | "hybrid" (dense + BM25 fused with RRF)

    @property
    def chunk_key(self):
        return f"{self.chunking}-{self.chunk_words}-{self.overlap_words}"

    def dict(self):
        return asdict(self)


EXPERIMENTS = [
    # baseline = what index_pdf.py already did
    Config("baseline_fixed1000_k4"),
    # chunk size / overlap
    Config("fixed300_o50_k4", chunk_words=300, overlap_words=50),
    Config("fixed500_o100_k4", chunk_words=500, overlap_words=100),
    Config("fixed500_o0_k4", chunk_words=500, overlap_words=0),
    # structure-aware chunking
    Config("section400_k4", chunking="section", chunk_words=400, overlap_words=50),
    Config("section400_k6", chunking="section", chunk_words=400, overlap_words=50, top_k=6),
    # top-k
    Config("section400_k2", chunking="section", chunk_words=400, overlap_words=50, top_k=2),
    Config("section400_k10", chunking="section", chunk_words=400, overlap_words=50, top_k=10),
    # embedding dimensions
    Config("section400_k6_d256", chunking="section", chunk_words=400, overlap_words=50, top_k=6, embed_dim=256),
    Config("section400_k6_d1536", chunking="section", chunk_words=400, overlap_words=50, top_k=6, embed_dim=1536),
    # retrieval strategy
    Config("section400_k6_hybrid", chunking="section", chunk_words=400, overlap_words=50, top_k=6, retrieval="hybrid"),
]
