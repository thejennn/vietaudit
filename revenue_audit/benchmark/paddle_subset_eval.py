import json, sys
from pathlib import Path
sys.path.insert(0, r"C:\Users\NhatBang\OneDrive\Desktop\quantum")
sys.stdout.reconfigure(encoding="utf-8")
from revenue_audit.docai import evaluate as ev

REPO = Path(r"C:\Users\NhatBang\OneDrive\Desktop\quantum")
samples = REPO / "data" / "docai_bench_v2"
manifest = json.loads((REPO / "data/processed/docai_paddle/manifest.json").read_text(encoding="utf-8"))
docs = {m["doc_id"] for m in manifest}
gts = [g for g in ev.load_ground_truth(samples, "test") if g["doc_id"] in docs]
customers = ev.load_customers(samples)
print("docs", len(gts), "levels", sum(len(ev.levels_of(g)) for g in gts))

paddle = ev.read_cache(REPO / "data/processed/docai_paddle/paddle_cache.jsonl", True, "paddle")
base = ev.read_cache(REPO / "results/docai_bench_v2_ocr.jsonl", True, None)
need = [(g["doc_id"], l) for g in gts for l in ev.levels_of(g)]
print("paddle cached", len(paddle), "missing", sum(k not in paddle for k in need))
print("base cached", len(base), "missing", sum(k not in base for k in need))

def report(name, cache):
    fr, dr = ev.score(gts, cache, customers, None, {}, False)
    rows = ev.summarize(fr, dr)
    print("==", name)
    for r in rows:
        if r["layout"] == "all" and not r["field"].startswith("_doc") and r["noise_level"] == "all":
            print(f"  {r['field']:14s} n={r['n']:<4} P={r['precision']} R={r['recall']} F1={r['f1']} sai={r['errors']} sai_khong_co={r['silent_errors']}")

report("paddle", paddle)
report("tesseract base", base)
