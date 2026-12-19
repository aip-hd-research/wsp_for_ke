"""Edit each fact separately in GPT-2 XL and measure native scores, KL, Mention, CF+ and WILD generations (resumable).
Usage: python run_eval.py --method Writer --ds zsre --split test --out Writer_zsre.jsonl"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ke import common, config as C, data as D, evaluate as E, wild as W  # noqa: E402
from ke.methods import get_method  # noqa: E402


def gate_values(model, tok, layer, j, prompt, gen):
    cap = []
    hk = model.transformer.h[layer].mlp.c_fc.register_forward_hook(lambda mm, i, o: cap.append(o[0, :, j].float().cpu()))
    try:
        with torch.no_grad():
            model(**tok(prompt, return_tensors="pt").to("cuda"))
            if gen:
                model(tok(prompt + gen, return_tensors="pt")["input_ids"].to("cuda"))
    finally:
        hk.remove()
    out = dict(z=cap[0][-1].item())
    if gen:
        out["z_gen"] = [round(float(v), 2) for v in cap[1][len(tok(prompt)["input_ids"]) - 1:]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True); ap.add_argument("--ds", choices=["cf", "zsre"], required=True)
    ap.add_argument("--split", default="test"); ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated case_ids of --split, in this order (zsRE replacement facts)")
    ap.add_argument("--wild-only", action="store_true", help="CF: skip facts without WILD material")
    ap.add_argument("--hp", default="{}", help="JSON keyword overrides for the method")
    ap.add_argument("--seed", type=int, default=C.EVAL_SEED)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model, tok = common.load_model()
    recs = D.load(a.ds, a.split, tok)
    if a.ids:
        by_id = {r["case_id"]: r for r in recs}; recs = [by_id[int(i)] for i in a.ids.split(",")]
    else:
        recs = recs[a.start:]; recs = recs[:a.n] if a.n else recs
    wild_cf = {}
    if a.ds == "cf":
        wild_cf = {r["case_id"]: r for r in json.load(open(os.path.join(C.WILD, "data", "counterfact-edit.json")))}
    raw_z = D.raw("zsre") if a.ds == "zsre" else None
    done = {json.loads(l)["case_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    hp = json.loads(a.hp)
    meth = get_method(a.method, model, tok, hp)
    gate = meth.gate_neuron() if hasattr(meth, "gate_neuron") else None
    for rec in recs:
        if rec["case_id"] in done:
            continue
        rr = rec["requested_rewrite"]; s = rr["subject"]
        if a.ds == "zsre":
            z = raw_z[rec["case_id"]] or {}
            if not (z.get("alt") or "").strip():
                print(json.dumps(dict(case_id=rec["case_id"], skipped="empty alt")), flush=True); continue
            rr["target_new"]["str"] = z["alt"]
            w_rew, w_reph, w_loc = rr["prompt"].format(s), z["rephrase"], z["loc"]
        else:
            wr = wild_cf.get(rec["case_id"])
            ok = wr is not None and wr["subject"] == s and wr["target_new"] == rr["target_new"]["str"]
            if not ok and a.wild_only:
                continue
            w_rew = rr["prompt"].format(s)
            w_reph, w_loc = (wr["rephrase_prompt"], wr["locality_prompt"]) if ok else (None, None)
        target = rr["target_new"]["str"]
        torch.manual_seed(a.seed + rec["case_id"])
        pre = E.measure_extras(model, tok, rec, a.ds)
        loc_pre = W.locality_tokens(model, tok, w_loc) if w_loc else None
        guard = common.WeightGuard(model, meth.touched)
        torch.cuda.synchronize(); t0 = time.time(); info = meth.apply(rec) or {}; torch.cuda.synchronize(); t_edit = time.time() - t0
        norms = {n: float(d.norm()) for n, d in guard.delta().items() if float(d.norm()) > 0}
        std = E.standard(model, tok, rec, a.ds)
        post = E.measure_extras(model, tok, rec, a.ds)
        wild = dict(rewrite_prompt=w_rew, rephrase_prompt=w_reph, locality_prompt=w_loc, target=target)
        for key, pr in (("rewrite", w_rew), ("rephrase", w_reph)):
            if not pr:
                continue
            wild[f"{key}_em"], wild[f"{key}_gen"] = W.generate(model, tok, pr, target)
            if gate is not None:
                g = gate_values(model, tok, *gate, pr, wild[f"{key}_gen"])
                wild[f"{key}_z"] = g["z"]
                if "z_gen" in g:
                    wild[f"{key}_z_gen"] = g["z_gen"]
        if w_loc:
            wild["locality_acc"] = float(W.locality_tokens(model, tok, w_loc) == loc_pre)
        guard.restore()
        m = E.summarize_record(a.ds, std, pre, post, tok, rec)
        row = dict(case_id=rec["case_id"], method=a.method, ds=a.ds, split=a.split, hp=hp, target=target, t_edit=round(t_edit, 2),
                   delta_norms=norms, metrics=m, wild=wild, info={k: v for k, v in info.items() if isinstance(v, (int, float, str))})
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(dict(case_id=rec["case_id"], t=round(t_edit, 1), PS=round(m["PS"], 3), gen=wild["rewrite_gen"][:40])), flush=True)


if __name__ == "__main__":
    main()
