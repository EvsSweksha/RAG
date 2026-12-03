"""Build outputs from results/*.json:
 - Gesci_RAG_Evaluation_filled.xlsx : original sheet with RAG Response + LLM Judge score/justification for the best config,
   plus a sheet per-config summary and a sheet with every config's per-question scores.
 - results/COMPARISON.md : experiment table (quality vs cost vs latency)
Usage: python -m rag.report [best_config_name]
"""
import json, sys
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill

from .config import EXPERIMENTS
from .core import ROOT

OUT = ROOT / "results"
COLS = ["config", "chunking", "chunk_words", "overlap_words", "embed_dim", "top_k", "retrieval", "n_chunks",
        "overall", "correctness", "citation", "conciseness", "pct_correct_ge4",
        "avg_latency_s", "p95_latency_s", "avg_prompt_tokens", "query_cost_per_100q", "index_embed_cost"]


def load():
    res = {}
    for c in EXPERIMENTS:
        p = OUT / f"{c.name}.json"
        if p.exists():
            res[c.name] = json.loads(p.read_text())
    return res


def main():
    res = load()
    best = sys.argv[1] if len(sys.argv) > 1 else max(res, key=lambda k: res[k]["summary"]["overall"])
    base = "baseline_fixed1000_k4"

    # ---- markdown comparison
    lines = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["summary"]["overall"]):
        lines.append("| " + " | ".join(str(v["summary"][c]) for c in COLS) + " |")
    (OUT / "COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- workbook
    wb = openpyxl.load_workbook(ROOT / "Gesci_RAG_Evaluation.xlsx")
    ws = wb.active
    rows = {r["n"]: r for r in res[best]["rows"]}
    hdr = ["Judge: correctness (1-5)", "Judge: citation (1-5)", "Judge: conciseness (1-5)", "Judge justification", "Sections retrieved"]
    for i, h in enumerate(hdr):
        ws.cell(1, 6 + i, h)
    ws.cell(1, 5, "LLM Judge score (0-100)")
    for r in range(2, ws.max_row + 1):
        n = ws.cell(r, 1).value
        if n in rows:
            x = rows[n]
            ws.cell(r, 4, x["answer"])
            ws.cell(r, 5, x["overall"])
            ws.cell(r, 6, x["correctness"]); ws.cell(r, 7, x["citation"]); ws.cell(r, 8, x["conciseness"])
            ws.cell(r, 9, x["justification"]); ws.cell(r, 10, ", ".join(x["sections_retrieved"]))
    for c, w in zip("ABCDEFGHIJ", [6, 50, 55, 60, 12, 12, 12, 12, 60, 24]):
        ws.column_dimensions[c].width = w
    for row in ws.iter_rows(min_row=1):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "C2"

    ex = wb.create_sheet("Experiments")
    ex.append(COLS)
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["summary"]["overall"]):
        ex.append([v["summary"][c] for c in COLS])
        if k == best:
            for c in ex[ex.max_row]:
                c.fill = PatternFill("solid", fgColor="C6EFCE")
    for c in ex[1]:
        c.font = Font(bold=True)

    pq = wb.create_sheet("Per-question scores")
    names = list(res)
    pq.append(["S.No", "Question"] + names)
    qs = res[names[0]]["rows"]
    for i, q in enumerate(qs):
        pq.append([q["n"], q["question"]] + [res[n]["rows"][i]["overall"] for n in names])
    for c in pq[1]:
        c.font = Font(bold=True)
    wb.save(ROOT / "Gesci_RAG_Evaluation_filled.xlsx")
    print("best:", best, "baseline:", res.get(base, {}).get("summary", {}).get("overall"))


if __name__ == "__main__":
    main()
