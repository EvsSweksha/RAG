"""Embeddings, Pinecone store, retrieval (dense / hybrid), answer generation and LLM judge."""
import json, math, os, re, time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec

from .chunking import make_chunks
from .config import GEN_MODEL, JUDGE_MODEL, EMBED_MODEL, PRICES

ROOT = Path(__file__).resolve().parent.parent
TXT_PATH = ROOT / "Gesci_Project.txt"
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)
load_dotenv(ROOT / ".env")
_genai = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
_pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])


def with_retry(fn, tries=8):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # rate limits / transient 5xx
            msg = str(e)
            transient = any(c in msg for c in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE"))
            if i == tries - 1 or not transient:
                raise
            time.sleep(min(60, 2 ** i + 1))


def cost(model, tin, tout):
    pi, po = PRICES[model]
    return (tin * pi + tout * po) / 1e6


# ------------------------------------------------------------------ embedding
def embed(texts, dim, task):
    vecs, tokens = [], 0
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        res = with_retry(lambda: _genai.models.embed_content(
            model=EMBED_MODEL, contents=batch,
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=dim)))
        for e in res.embeddings:
            v = e.values
            n = math.sqrt(sum(x * x for x in v)) or 1.0   # truncated dims are not unit-length
            vecs.append([x / n for x in v])
        tokens += sum(len(t.split()) for t in batch) * 4 // 3   # rough token estimate (embed API returns no usage)
    return vecs, tokens


# ------------------------------------------------------------------ index build
def build_index(cfg):
    """Chunk -> embed -> upsert into Pinecone (index per dimension, namespace per chunking scheme)."""
    chunks = make_chunks(TXT_PATH, cfg)
    ns = f"{cfg.chunk_key}-d{cfg.embed_dim}"
    index_name = "gesci-rag" if cfg.embed_dim == 768 else f"gesci-rag-{cfg.embed_dim}"
    if not _pc.has_index(index_name):
        _pc.create_index(name=index_name, dimension=cfg.embed_dim, metric="cosine",
                         spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        while not _pc.describe_index(index_name).status["ready"]:
            time.sleep(2)
    index = _pc.Index(index_name)
    meta_path = CACHE / f"{ns}.json"
    if meta_path.exists():
        info = json.loads(meta_path.read_text())
    else:
        t0 = time.time()
        vecs, toks = embed([c["text"] for c in chunks], cfg.embed_dim, "RETRIEVAL_DOCUMENT")
        recs = [{"id": f"{ns}-{n}", "values": v,
                 "metadata": {"text": c["text"], "page_start": c["page_start"], "page_end": c["page_end"],
                              "sections": c["sections"]}}
                for n, (c, v) in enumerate(zip(chunks, vecs))]
        for i in range(0, len(recs), 20):
            with_retry(lambda: index.upsert(vectors=recs[i:i + 20], namespace=ns))
        info = {"n_chunks": len(chunks), "embed_tokens": toks, "embed_cost": cost(EMBED_MODEL, toks, 0),
                "index_seconds": round(time.time() - t0, 1)}
        meta_path.write_text(json.dumps(info))
    # serverless indexes are eventually consistent: wait until every vector is visible before querying
    for _ in range(60):
        ns_stats = index.describe_index_stats().namespaces.get(ns)
        if ns_stats and ns_stats.vector_count >= len(chunks):
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"namespace {ns} not fully populated")
    return index, ns, chunks, info


# ------------------------------------------------------------------ retrieval
def _tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(_tok(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for c in self.docs for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q):
        out = []
        for c, L in zip(self.docs, self.len):
            s = 0.0
            for t in set(_tok(q)):
                if t in c:
                    s += self.idf[t] * c[t] * (self.k1 + 1) / (c[t] + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out


class Retriever:
    def __init__(self, cfg):
        self.cfg = cfg
        self.index, self.ns, self.chunks, self.info = build_index(cfg)
        self.bm25 = BM25([c["text"] for c in self.chunks]) if cfg.retrieval == "hybrid" else None

    def _dense(self, q, n):
        v, _ = embed([q], self.cfg.embed_dim, "RETRIEVAL_QUERY")
        res = with_retry(lambda: self.index.query(vector=v[0], top_k=n, include_metadata=True, namespace=self.ns))
        return [(int(m["id"].rsplit("-", 1)[1]), m["metadata"]) for m in res["matches"]]

    def retrieve(self, q):
        k = self.cfg.top_k
        if self.cfg.retrieval == "dense":
            out = [m for _, m in self._dense(q, k)]
            if not out:
                raise RuntimeError("empty retrieval result (index not ready?)")
            return out
        # hybrid: reciprocal-rank fusion of dense top-20 and BM25 top-20
        dense = self._dense(q, 20)
        sc = self.bm25.scores(q)
        bm = sorted(range(len(sc)), key=lambda i: -sc[i])[:20]
        rrf = Counter()
        for r, (i, _) in enumerate(dense):
            rrf[i] += 1 / (60 + r)
        for r, i in enumerate(bm):
            rrf[i] += 1 / (60 + r)
        out = []
        for i, _ in rrf.most_common(k):
            c = self.chunks[i]
            out.append({"text": c["text"], "page_start": c["page_start"], "page_end": c["page_end"],
                        "sections": c["sections"]})
        return out


# ------------------------------------------------------------------ generation
GEN_SYSTEM = """You are an HR assistant answering questions about GESCI's Human Resource Policies and Procedures Manual.
Use ONLY the numbered context passages. Rules:
- Answer concisely (1-3 sentences) and include the specific figures, durations or conditions asked for.
- Cite the manual section number(s) that support the answer, e.g. "(Section 5.2.1)". Use section numbers shown in the passages; if none are shown, use the section numbers visible in the passage text.
- If the manual does not state the answer, say so plainly and mention what it does state that is closest. Do not invent facts.
- If the question has a false premise or an edge case (e.g. a contract length the manual does not cover), point that out."""


def format_context(passages):
    return "\n\n".join(
        f"[Passage {i + 1} | sections {', '.join(p['sections'])} | pages {int(p['page_start'])}-{int(p['page_end'])}]\n{p['text']}"
        for i, p in enumerate(passages))


def generate(question, passages):
    t0 = time.time()
    r = with_retry(lambda: _genai.models.generate_content(
        model=GEN_MODEL, contents=f"CONTEXT:\n{format_context(passages)}\n\nQUESTION: {question}",
        config=types.GenerateContentConfig(system_instruction=GEN_SYSTEM, temperature=0.0)))
    u = r.usage_metadata
    tin, tout = u.prompt_token_count or 0, u.candidates_token_count or 0
    return {"answer": (r.text or "").strip(), "gen_seconds": time.time() - t0, "gen_in": tin, "gen_out": tout,
            "gen_cost": cost(GEN_MODEL, tin, tout)}


# ------------------------------------------------------------------ judge
JUDGE_SYSTEM = """You are a strict, fair grader of a RAG system for an HR policy manual.
Compare the RESPONSE to the EXPECTED ANSWER (which includes the correct manual section in parentheses) and score 1-5 on each criterion:
- correctness: are the facts/figures/conditions in the response consistent with the expected answer and complete for the question? (5 = fully correct; 3 = partially correct or missing a key part; 1 = wrong or contradicts). If the expected answer says the manual does not specify something, a response that invents a value scores low.
- citation: does the response cite the same manual section(s) as the expected answer? (5 = cites the expected section(s); 3 = cites a related/parent section or only some; 1 = no citation or wrong section). If the expected answer names no section, score 5 when the response cites none or only plausible ones.
- conciseness: is the response direct and free of irrelevant detail while still complete? (5 = tight; 3 = some padding; 1 = rambling or evasive).
Give a 1-3 sentence justification naming any wrong/missing facts or sections. Be consistent: do not reward length."""

JUDGE_SCHEMA = {"type": "object", "properties": {
    "correctness": {"type": "integer"}, "citation": {"type": "integer"}, "conciseness": {"type": "integer"},
    "justification": {"type": "string"}},
    "required": ["correctness", "citation", "conciseness", "justification"]}


def judge(question, expected, response):
    t0 = time.time()
    r = with_retry(lambda: _genai.models.generate_content(
        model=JUDGE_MODEL,
        contents=f"QUESTION: {question}\n\nEXPECTED ANSWER: {expected}\n\nRESPONSE: {response}",
        config=types.GenerateContentConfig(system_instruction=JUDGE_SYSTEM, temperature=0.0,
                                           response_mime_type="application/json", response_schema=JUDGE_SCHEMA,
                                           thinking_config=types.ThinkingConfig(thinking_budget=512))))
    d = json.loads(r.text)
    u = r.usage_metadata
    tin = u.prompt_token_count or 0
    tout = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
    for k in ("correctness", "citation", "conciseness"):
        d[k] = max(1, min(5, int(d[k])))
    # weighted 0-100 overall: correctness matters most
    d["overall"] = round(100 * ((0.5 * d["correctness"] + 0.3 * d["citation"] + 0.2 * d["conciseness"]) - 1) / 4, 1)
    d["judge_seconds"] = time.time() - t0
    d["judge_cost"] = cost(JUDGE_MODEL, tin, tout)
    return d
