"""Load the HR manual and chunk it (fixed sliding window or section-aware)."""
import re

SUBSEC = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+(\S.*)$")        # 3.6.3 Decisions ...
TOPSEC = re.compile(r"^(\d+)\.?\s+([A-Z][A-Z ,&/\-]{3,})$")  # 3 RECRUITMENT AND APPOINTMENT


def load_pages(path):
    raw = open(path, encoding="utf-8").read()
    parts = re.split(r"--- Page (\d+) ---", raw)
    return [(int(parts[i]), parts[i + 1]) for i in range(1, len(parts), 2)]


def _heading(line):
    line = line.strip()
    m = TOPSEC.match(line)
    if m:
        return m.group(1), m.group(2).title()
    m = SUBSEC.match(line)
    if m and len(line.split()) <= 12 and not line.endswith((".", ";", ":")) :
        return m.group(1), m.group(2)
    return None


def fixed_chunks(pages, size, overlap):
    """Sliding word window. Each word remembers its page and the section it sits in (for metadata/citations)."""
    words, cur = [], "0"
    for p, t in pages:
        for line in t.splitlines():
            h = _heading(line)
            if h:
                cur = h[0]
            words.extend((w, p, cur) for w in line.split())
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        win = words[start:start + size]
        out.append({"text": " ".join(w for w, _, _ in win), "page_start": win[0][1], "page_end": win[-1][1],
                    "sections": list(dict.fromkeys(s for _, _, s in win))})
        if start + size >= len(words):
            break
    return out


def section_chunks(pages, max_words, overlap, min_words=80):
    """Split on numbered headings; prefix each chunk with its section id/title so the id is embedded and citable."""
    blocks, cur = [], {"id": "0", "title": "Front matter", "lines": [], "page": pages[0][0]}
    for page, text in pages:
        for line in text.splitlines():
            h = _heading(line)
            if h:
                blocks.append(cur)
                cur = {"id": h[0], "title": h[1], "lines": [], "page": page}
            elif line.strip():
                cur["lines"].append((line.strip(), page))
    blocks.append(cur)

    # merge tiny sections into the following one so we don't create fragments with no content
    merged, carry = [], None
    for b in blocks:
        nwords = sum(len(l.split()) for l, _ in b["lines"])
        if carry:
            b = {"id": carry["id"] + "," + b["id"], "title": carry["title"] + " / " + b["title"],
                 "lines": carry["lines"] + b["lines"], "page": carry["page"]}
            nwords += sum(len(l.split()) for l, _ in carry["lines"])
            carry = None
        if nwords < min_words:
            carry = b
        else:
            merged.append(b)
    if carry:
        merged.append(carry)

    out = []
    for b in merged:
        words = [(w, p) for l, p in b["lines"] for w in l.split()]
        header = f"[Section {b['id']}: {b['title']}]"
        step = max(1, max_words - overlap)
        for start in range(0, max(1, len(words)), step):
            win = words[start:start + max_words]
            if not win:
                break
            out.append({"text": header + " " + " ".join(w for w, _ in win),
                        "page_start": win[0][1], "page_end": win[-1][1], "sections": b["id"].split(",")})
            if start + max_words >= len(words):
                break
    return out


def make_chunks(path, cfg):
    pages = load_pages(path)
    if cfg.chunking == "fixed":
        return fixed_chunks(pages, cfg.chunk_words, cfg.overlap_words)
    return section_chunks(pages, cfg.chunk_words, cfg.overlap_words)
