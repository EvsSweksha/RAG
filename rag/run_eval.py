"""Run all questions through one config: retrieve -> generate -> judge. Saves results/<name>.json."""
import argparse, json, statistics, time
from concurrent.futures import ThreadPoolExecutor

import openpyxl

from .config import EXPERIMENTS
from .core import Retriever, generate, judge, ROOT

XLSX = ROOT / "Gesci_RAG_Evaluation.xlsx"
OUT = ROOT / "results"


def load_questions():
    ws = openpyxl.load_workbook(XLSX).active
    return [dict(n=r[0], question=r[1], expected=r[2]) for r in ws.iter_rows(min_row=2, values_only=True) if r[1]]


def run(cfg, workers=4, limit=None):
    qs = load_questions()[:limit]
    ret = Retriever(cfg)

    def one(q):
        t0 = time.time()
        passages = ret.retrieve(q["question"])
        t_ret = time.time() - t0
        g = generate(q["question"], passages)
        j = judge(q["question"], q["expected"], g["answer"])
        return {**q, **g, **j, "retrieve_seconds": t_ret,
                "latency": t_ret + g["gen_seconds"],  # user-facing latency = retrieve + generate (judge excluded)
                "sections_retrieved": sorted({s for p in passages for s in p["sections"]}),
                "pages_retrieved": sorted({int(p["page_start"]) for p in passages})}

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, qs))
    m = lambda k: statistics.mean(r[k] for r in rows)
    summary = {
        "config": cfg.name, **cfg.dict(), "n": len(rows),
        "correctness": round(m("correctness"), 2), "citation": round(m("citation"), 2),
        "conciseness": round(m("conciseness"), 2), "overall": round(m("overall"), 1),
        "pct_correct_ge4": round(100 * sum(r["correctness"] >= 4 for r in rows) / len(rows), 1),
        "avg_latency_s": round(m("latency"), 2),
        "p95_latency_s": round(sorted(r["latency"] for r in rows)[int(.95 * (len(rows) - 1))], 2),
        "avg_prompt_tokens": round(m("gen_in")),
        "query_cost_per_100q": round(100 * statistics.mean(r["gen_cost"] for r in rows), 4),
        "judge_cost_total": round(sum(r["judge_cost"] for r in rows), 4),
        "n_chunks": ret.info["n_chunks"], "index_embed_cost": round(ret.info["embed_cost"], 5),
    }
    OUT.mkdir(exist_ok=True)
    if not limit:
        (OUT / f"{cfg.name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="experiment names (default: all not yet run)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for c in [c for c in EXPERIMENTS if not a.names or c.name in a.names]:
        if (OUT / f"{c.name}.json").exists() and not a.force and not a.limit:
            print("skip (done)", c.name)
            continue
        t0 = time.time()
        s = run(c, a.workers, a.limit)
        print(f"{c.name}: overall={s['overall']} corr={s['correctness']} cite={s['citation']} conc={s['conciseness']} "
              f"lat={s['avg_latency_s']}s cost/100q=${s['query_cost_per_100q']} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
