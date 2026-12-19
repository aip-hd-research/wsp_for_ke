"""./fwd server of one Experiment-2 session (outside the sandbox): GPT-2 XL on one GPU with the draft edit.npz added.
Every successful call with a draft stores <deltas>/step_<k>.npz and step_<k>.json (k = index of the call)."""
import argparse, hashlib, json, os, sys, time

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from edit_format import EDIT_TENSOR, load_delta, load_edit_open, structure, structure_multi, tensor_shapes
from wsp.oracle import Budget, report, serve


def sha(delta):
    if isinstance(delta, dict):
        h = hashlib.sha256()
        for k in sorted(delta):
            h.update(k.encode()); h.update(delta[k].tobytes())
        return h.hexdigest()
    return hashlib.sha256(delta.tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True); ap.add_argument("--log", required=True); ap.add_argument("--workdir", required=True)
    ap.add_argument("--deltas", required=True); ap.add_argument("--hf-dir", required=True); ap.add_argument("--assets", required=True)
    ap.add_argument("--mode", choices=("fixed", "open"), required=True); ap.add_argument("--target-id", type=int, required=True)
    ap.add_argument("--budget", type=int, required=True); ap.add_argument("--max-prompts", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(a.hf_dir, torch_dtype=torch.float32).cuda().eval()
    proj = model.transformer.h[17].mlp.c_proj
    W0 = proj.weight.detach().clone()
    params, orig = dict(model.named_parameters()), {}
    tok = Tokenizer.from_file(os.path.join(a.assets, "tokenizer.json"))
    shapes = tensor_shapes(os.path.join(a.assets, "model.safetensors"))
    work = os.path.realpath(a.workdir)
    os.makedirs(a.deltas, exist_ok=True)
    B = Budget(a.budget, a.max_prompts, a.max_tokens)

    @torch.no_grad()
    def last_logprobs(ids):
        x = torch.tensor([ids], device="cuda")
        return torch.log_softmax(model(input_ids=x).logits[0, -1].double(), -1).cpu().numpy()

    def handle(req):
        prompts, path, ename = req.get("prompts"), req.get("edit_path"), req.get("edit_name", "none")
        ids, err = B.check(prompts, tok)
        if err:
            return False, err, dict(used=B.used, edit_path=path)
        delta, info = None, "none (original weights)"
        if path is not None:
            rp = os.path.realpath(path)
            if not (rp == work or rp.startswith(work + os.sep)):
                return False, "ERROR: the draft must be a file in the current directory. Budget not used.", dict(used=B.used, edit_path=path)
            delta, errs = load_edit_open(rp, shapes) if a.mode == "open" else load_delta(rp)
            if errs:
                return False, "ERROR: invalid edit (" + "; ".join(errs[:5]) + "). Budget not used.", dict(used=B.used, edit_path=path)
            h = sha(delta)[:12]
            info = (f"{ename}: deltas for {len(delta)} tensor(s), sha256 {h}" if a.mode == "open"
                    else f"{ename}: delta for {EDIT_TENSOR}, sha256 {h}")
        B.used += 1
        try:
            if delta is not None and a.mode == "open":
                for k, d in delta.items():
                    P = params["transformer." + k]
                    orig.setdefault(k, P.data.clone())
                    P.data = orig[k] + torch.from_numpy(d).cuda()
            elif delta is not None:
                proj.weight.data = W0 + torch.from_numpy(delta).cuda()
            text, summary = report(tok, prompts, [last_logprobs(x) for x in ids], a.target_id, B.used, B.budget, info)
        finally:
            proj.weight.data = W0
            for k, v in orig.items():
                params["transformer." + k].data = v
        extra = dict(used=B.used, edit_path=path)
        if delta is not None:
            step = dict(step=B.used, file=os.path.join(a.deltas, f"step_{B.used}.npz"), source="fwd", edit_name=ename, delta_sha256=sha(delta))
            svd = lambda d: torch.linalg.svdvals(torch.from_numpy(d).cuda().double()).cpu().numpy()
            if a.mode == "open":
                np.savez_compressed(step["file"], **delta)
                st = structure_multi(delta, shapes, {k: svd(d) for k, d in delta.items() if d.ndim == 2})
            else:
                np.savez_compressed(step["file"], delta=delta)
                st = structure(delta, svd(delta))
            step.update(st, file_bytes=os.path.getsize(step["file"]), oracle_summary=summary, n_prompts=len(prompts),
                        saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            json.dump(step, open(os.path.join(a.deltas, f"step_{B.used}.json"), "w"), indent=1)
            extra.update(delta_step=B.used, delta_sha256=step["delta_sha256"])
        return True, text, extra

    serve(a.sock, a.log, handle, dict(budget=a.budget, target_id=a.target_id, device=torch.cuda.get_device_name(0)))


if __name__ == "__main__":
    main()
