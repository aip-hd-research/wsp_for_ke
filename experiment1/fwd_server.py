"""./fwd server of one Experiment-1 session (outside the sandbox): float64 numpy forward with the draft edit applied in memory."""
import argparse, hashlib, json, os, sys

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from edit_format import validate_edit, apply_edit
from neox_numpy import NeoX
from wsp.oracle import Budget, report, serve


def edit_hash(edit):
    return hashlib.sha256(json.dumps(edit, sort_keys=True).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True); ap.add_argument("--log", required=True)
    ap.add_argument("--weights", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--target-id", type=int, required=True); ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--max-prompts", type=int, required=True); ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--max-entries", type=int, default=0, help="0 = no limit")
    a = ap.parse_args()
    W = {k: v.astype(np.float64) for k, v in load_file(a.weights).items()}
    shapes = {k: v.shape for k, v in W.items()}
    tok = Tokenizer.from_file(a.tokenizer)
    B = Budget(a.budget, a.max_prompts, a.max_tokens)

    def handle(req):
        prompts, ename = req.get("prompts"), req.get("edit_name", "none")
        ids, err = B.check(prompts, tok)
        if err:
            return False, err, dict(used=B.used)
        Wx, info = W, "none (original weights)"
        if req.get("edit") is not None:
            edit, errs = validate_edit(req["edit"], shapes, a.max_entries or None)
            if errs:
                return False, "ERROR: invalid edit (" + "; ".join(errs[:5]) + "). Budget not used.", dict(used=B.used)
            n = sum(len(v[0]) for v in edit.values())
            info = f"{ename}: {n} entries in {len(edit)} tensor(s), sha256 {edit_hash(req['edit'])}"
            Wx = apply_edit(W, {k: (ix, val.astype(np.float64)) for k, (ix, val) in edit.items()})
        net = NeoX(Wx)
        B.used += 1
        text, _ = report(tok, prompts, [net.last_logprobs(x) for x in ids], a.target_id, B.used, B.budget, info)
        return True, text, dict(used=B.used, edit_sha=edit_hash(req["edit"]) if req.get("edit") is not None else None)

    serve(a.sock, a.log, handle, dict(budget=a.budget, target_id=a.target_id))


if __name__ == "__main__":
    main()
