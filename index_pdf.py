import os
import re
import sys
import time
 
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec
 
# ----------------------------- Configuration -----------------------------
TXT_PATH = "Gesci_Project.txt"
INDEX_NAME = "gesci-rag"
NAMESPACE = "gesci-hr-manual"
CHUNK_WORDS = 1000        # words per chunk
OVERLAP_WORDS = 200       # words shared between consecutive chunks
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768           # must match the Pinecone index dimension
EMBED_BATCH = 50          # chunks per embedding call
UPSERT_BATCH = 20         # vectors per Pinecone upsert
# --------------------------------------------------------------------------
 
 
def load_pages(path):
    """Read the txt and split it on the '--- Page N ---' markers -> [(page_no, text), ...]."""
    raw = open(path, encoding="utf-8").read()
    parts = re.split(r"--- Page (\d+) ---", raw)  # ['', '1', text, '2', text, ...]
    return [(int(parts[i]), parts[i + 1]) for i in range(1, len(parts), 2)]
 
 
def chunk_pages(pages):
    """Sliding-window word chunks; each chunk remembers the pages it spans."""
    words = []  # (word, page_no)
    for page_no, text in pages:
        words.extend((w, page_no) for w in text.split())
 
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + CHUNK_WORDS]
        chunks.append({
            "text": " ".join(w for w, _ in window),
            "page_start": window[0][1],
            "page_end": window[-1][1],
        })
        if start + CHUNK_WORDS >= len(words):
            break
    print(f"Created {len(chunks)} chunks ({CHUNK_WORDS} words, {OVERLAP_WORDS} overlap).")
    return chunks
 
 
def embed_texts(client, texts):
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + EMBED_BATCH],
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBED_DIM,
            ),
        )
        vectors.extend(e.values for e in res.embeddings)
        print(f"   embedded {len(vectors)}/{len(texts)}")
    return vectors
 
 
def get_or_create_index(pc):
    if not pc.has_index(INDEX_NAME):
        print(f"Creating Pinecone index '{INDEX_NAME}' ...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(2)
    return pc.Index(INDEX_NAME)
 
 
def main():
    load_dotenv()
    google_key = os.getenv("GOOGLE_API_KEY")
    pinecone_key = os.getenv("PINECONE_API_KEY")
    if not google_key or not pinecone_key:
        sys.exit("Missing GOOGLE_API_KEY or PINECONE_API_KEY in .env")
    if not os.path.exists(TXT_PATH):
        sys.exit(f"File not found: {TXT_PATH}")
 
    client = genai.Client(api_key=google_key)
    pc = Pinecone(api_key=pinecone_key)
 
    print("1) Reading text ...")
    pages = load_pages(TXT_PATH)
    print(f"   {len(pages)} pages")
 
    print("2) Chunking ...")
    chunks = chunk_pages(pages)
 
    print("3) Embedding ...")
    vectors = embed_texts(client, [c["text"] for c in chunks])
 
    print("4) Upserting to Pinecone ...")
    index = get_or_create_index(pc)
    records = [
        {
            "id": f"{TXT_PATH}-chunk-{n}",
            "values": vec,
            "metadata": {
                "text": c["text"],
                "source": TXT_PATH,
                "page_start": c["page_start"],
                "page_end": c["page_end"],
            },
        }
        for n, (c, vec) in enumerate(zip(chunks, vectors))
    ]
    for i in range(0, len(records), UPSERT_BATCH):
        index.upsert(vectors=records[i:i + UPSERT_BATCH], namespace=NAMESPACE)
        print(f"   upserted {min(i + UPSERT_BATCH, len(records))}/{len(records)}")
 
    time.sleep(5)  # let the serverless index become consistent
    print(index.describe_index_stats())
    print("Done.")
 
 
if __name__ == "__main__":
    main()
 