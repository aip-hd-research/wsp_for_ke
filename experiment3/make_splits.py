"""Draw the dev / test / pool splits and the CounterFact template split; Exp 2 subjects are excluded from dev and test.
Usage: python make_splits.py --exp2-facts ../experiment2/facts.jsonl --out data/splits.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ke import data as D  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--exp2-facts", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    exp2 = {json.loads(l)["subject"] for l in open(a.exp2_facts)}
    json.dump(D.make_splits(exp2), open(a.out, "w"), indent=1)
