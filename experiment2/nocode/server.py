"""Tool server without own code (outside the sandbox, GPT-2 XL on one GPU): read-only commands, ./fwd and the PreToolUse hook.
Wire format (client -> server): lines <secret> / <command> / base64(arg) ... / '.'; reply: text, then close."""
import argparse, base64, hashlib, json, os, re, socket, sys, threading, time

import numpy as np, torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import edit_json as EJ
from edit_format import structure, structure_multi, tensor_shapes
COMMANDS = ("fwd", "act", "weight", "unembed", "show", "lens", "dot")
SITES = ("resid", "mlp_in", "mlp_act", "mlp_out", "attn_out")
SAFE_OUT = re.compile(r"[A-Za-z0-9_./=:,+\- ]")
MAX_VECTORS = 1000


def bash_grammar(cmd):
    """-> None or a reason. Outside quotes only [A-Za-z0-9_./=:,+-] and spaces; inside '...' no newlines; inside "..." no $ ` \\ ! or newlines."""
    if not isinstance(cmd, str) or not cmd.strip():
        return "empty command"
    q = None
    for ch in cmd:
        if ch in "\n\r\0":
            return "newlines are not allowed"
        if q == "'":
            if ch == "'":
                q = None
            continue
        if q == '"':
            if ch == '"':
                q = None
            elif ch in "$`\\!":
                return f"character {ch!r} is not allowed"
            continue
        if ch in "'\"":
            q = ch; continue
        if not SAFE_OUT.fullmatch(ch):
            return f"character {ch!r} is not allowed outside quotes"
    if q:
        return "unbalanced quotes"
    first = cmd.strip().split(" ")[0]
    if first not in tuple("./" + c for c in COMMANDS):
        return "only these commands can be run: " + ", ".join("./" + c for c in COMMANDS)
    return None


class Server:
    def __init__(self, a):
        self.a = a
        self.mode = a.mode
        self.work = os.path.realpath(a.workdir)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        self.model = AutoModelForCausalLM.from_pretrained(a.hf_dir, dtype=torch.float32).cuda().eval()
        self.tf = self.model.transformer
        self.params = {k[len("transformer."):]: p for k, p in self.model.named_parameters() if k.startswith("transformer.")}
        self.shapes = {k: tuple(p.shape) for k, p in self.params.items()}
        self.tok = Tokenizer.from_file(os.path.join(a.assets, "tokenizer.json"))
        self.file_shapes = tensor_shapes(os.path.join(a.assets, "model.safetensors"))
        self.vectors, self.prov = {}, {}
        self.used = 0
        self.lock = threading.Lock()
        self.last_valid = None            # (edit.json text, compiled deltas, ops summary, sha) of the last valid edit.json
        self.logf = open(a.log, "a", buffering=1)
        os.makedirs(a.deltas, exist_ok=True)

    def L(self, rec):
        rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%S"); self.logf.write(json.dumps(rec, default=str) + "\n"); self.logf.flush()

    def writable(self, name):
        if self.mode == "fixed":
            return name == "h.17.mlp.c_proj.weight"
        return name in self.shapes and name not in ("wte.weight", "wpe.weight")

    def original(self, name):
        return self.params[name].detach().float().cpu().numpy().copy()

    def tshow(self, i):
        return json.dumps(self.tok.decode([int(i)]), ensure_ascii=True)

    def save_vec(self, name, v, prov):
        if not EJ.NAME_RX.match(name or ""):
            raise ValueError("--save needs a name of 1-32 characters [A-Za-z0-9_]")
        if name not in self.vectors and len(self.vectors) >= MAX_VECTORS:
            raise ValueError(f"at most {MAX_VECTORS} saved vectors")
        over = name in self.vectors
        self.vectors[name] = np.asarray(v, dtype=np.float32); self.prov[name] = dict(prov, saved=time.strftime("%H:%M:%S"))
        return f"saved {name}: dim {v.shape[0]}, norm {float(np.linalg.norm(v)):.4g}" + (" (replaced the earlier vector of this name)" if over else "")

    def encode(self, prompt):
        ids = self.tok.encode(prompt).ids
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) > self.a.max_tokens:
            raise ValueError(f"prompt longer than {self.a.max_tokens} tokens")
        return ids

    @staticmethod
    def opts(argv, spec, n_pos):
        """spec: {'--flag': takes_value(bool)}; repeated flags allowed only for '--prompt'. -> (positionals, {flag: value or list})."""
        pos, kv, i = [], {}, 0
        while i < len(argv):
            x = argv[i]
            if x in spec:
                if i + 1 >= len(argv):
                    raise ValueError(f"{x} needs a value")
                if x == "--prompt":
                    kv.setdefault(x, []).append(argv[i + 1])
                elif x in kv:
                    raise ValueError(f"{x} given twice")
                else:
                    kv[x] = argv[i + 1]
                i += 2
            elif x.startswith("--") and len(x) > 2 and x not in spec:
                raise ValueError(f"unknown option {x}")
            else:
                pos.append(x); i += 1
        if len(pos) != n_pos:
            raise ValueError(f"expected {n_pos} positional argument(s), got {len(pos)}")
        return pos, kv

    def as_int(self, s, what):
        try:
            return int(s)
        except (TypeError, ValueError):
            raise ValueError(f"{what} must be an integer")

    def c_act(self, argv, rec):
        (prompt,), kv = self.opts(argv, {"--layer": 1, "--site": 1, "--pos": 1, "--save": 1}, 1)
        for f in ("--layer", "--site", "--pos", "--save"):
            if f not in kv:
                raise ValueError(f"missing {f}")
        L, site = self.as_int(kv["--layer"], "--layer"), kv["--site"]
        if site not in SITES:
            raise ValueError(f"--site must be one of {', '.join(SITES)}")
        if not (0 <= L <= 47 or (site == "resid" and L == 48)):
            raise ValueError("--layer must be 0..47 (resid: 0..48)")
        ids = self.encode(prompt)
        toks = [self.tok.decode([i]) for i in ids]
        p = kv["--pos"]
        if p == "last":
            pi = len(ids) - 1
        elif re.fullmatch(r"-?\d+", p):
            pi = int(p); pi = pi + len(ids) if pi < 0 else pi
            if not 0 <= pi < len(ids):
                raise ValueError(f"--pos {p} out of range (prompt has {len(ids)} tokens)")
        else:
            hits = [i for i, t in enumerate(toks) if t == p] or [i for i, t in enumerate(toks) if t.strip() == p.strip()]
            if not hits:
                raise ValueError(f"token {json.dumps(p)} not in the prompt")
            if len(hits) > 1:
                raise ValueError(f"token {json.dumps(p)} occurs at positions {hits}; give the index")
            pi = hits[0]
        cap = {}
        if site == "resid":
            mod = self.tf.h[L] if L < 48 else self.tf.ln_f
            h = mod.register_forward_pre_hook(lambda m, args, kw: cap.__setitem__("x", args[0] if args else kw["hidden_states"]), with_kwargs=True)
        elif site == "attn_out":
            h = self.tf.h[L].attn.register_forward_hook(lambda m, i, o: cap.__setitem__("x", o[0] if isinstance(o, tuple) else o))
        elif site == "mlp_in":
            h = self.tf.h[L].mlp.register_forward_pre_hook(lambda m, i: cap.__setitem__("x", i[0]))
        elif site == "mlp_act":
            h = self.tf.h[L].mlp.c_proj.register_forward_pre_hook(lambda m, i: cap.__setitem__("x", i[0]))
        else:
            h = self.tf.h[L].mlp.register_forward_hook(lambda m, i, o: cap.__setitem__("x", o))
        try:
            with torch.no_grad():
                self.model(input_ids=torch.tensor([ids], device="cuda"))
        finally:
            h.remove()
        v = cap["x"][0, pi].double().cpu().numpy()
        rec.update(kind="act", prompt=prompt, layer=L, site=site, pos=pi, pos_token=toks[pi], n_tokens=len(ids), name=kv["--save"])
        msg = self.save_vec(kv["--save"], v, dict(kind="act", prompt=prompt, layer=L, site=site, pos=pi, token=toks[pi]))
        tl = " ".join(f"{i}:{json.dumps(t, ensure_ascii=True)}" for i, t in enumerate(toks))
        return f"{msg}\n{site} at layer {L}, position {pi} ({json.dumps(toks[pi], ensure_ascii=True)}); tokens: {tl}"

    def c_weight(self, argv, rec):
        (name,), kv = self.opts(argv, {"--row": 1, "--col": 1, "--save": 1}, 1)
        if name not in self.shapes or name.endswith(".attn.bias") or name.endswith(".attn.masked_bias"):
            raise ValueError(f"unknown tensor {name!r} (names as in architecture.md)")
        if "--save" not in kv:
            raise ValueError("missing --save")
        shp, W = self.shapes[name], self.params[name]
        if len(shp) == 2:
            if ("--row" in kv) == ("--col" in kv):
                raise ValueError("give exactly one of --row i or --col j")
            if "--row" in kv:
                i = self.as_int(kv["--row"], "--row"); ax = "row"
                if not 0 <= i < shp[0]:
                    raise ValueError(f"--row must be 0..{shp[0] - 1}")
                v = W[i].detach().double().cpu().numpy()
            else:
                i = self.as_int(kv["--col"], "--col"); ax = "col"
                if not 0 <= i < shp[1]:
                    raise ValueError(f"--col must be 0..{shp[1] - 1}")
                v = W[:, i].detach().double().cpu().numpy()
        else:
            if "--row" in kv or "--col" in kv:
                raise ValueError(f"{name} is 1-dim; give no --row/--col (the whole vector is saved)")
            ax, i, v = "all", None, W.detach().double().cpu().numpy()
        rec.update(kind="weight", tensor=name, axis=ax, index=i, name=kv["--save"])
        return self.save_vec(kv["--save"], v, dict(kind="weight", tensor=name, axis=ax, index=i)) + f"\n{name} {list(shp)}, {ax} {'' if i is None else i}".rstrip()

    def c_unembed(self, argv, rec):
        (t,), kv = self.opts(argv, {"--save": 1}, 1)
        if "--save" not in kv:
            raise ValueError("missing --save")
        ids = self.tok.encode(t).ids
        if len(ids) != 1:
            raise ValueError(f"{json.dumps(t)} is {len(ids)} tokens, not one (mind the leading space, e.g. \" Paris\")")
        v = self.params["wte.weight"][ids[0]].detach().double().cpu().numpy()
        rec.update(kind="unembed", token=t, token_id=ids[0], name=kv["--save"])
        return self.save_vec(kv["--save"], v, dict(kind="unembed", token=t, token_id=ids[0])) + f"\ntoken {json.dumps(t)} = id {ids[0]}"

    def get(self, n):
        if n not in self.vectors:
            raise ValueError(f"no saved vector named {n!r}")
        return self.vectors[n].astype(np.float64)

    def c_show(self, argv, rec):
        (n,), kv = self.opts(argv, {"--top": 1}, 1)
        k = self.as_int(kv.get("--top", "10"), "--top")
        if not 1 <= k <= 50:
            raise ValueError("--top must be 1..50")
        v = self.get(n); idx = np.argsort(-np.abs(v))[:k]
        rec.update(kind="show", name=n, top=k)
        return (f"{n}: dim {v.shape[0]}, norm {np.linalg.norm(v):.4g}, mean {v.mean():.4g}, max {v.max():.4g}, min {v.min():.4g}\n"
                f"largest |entries| (index: value): " + ", ".join(f"{int(i)}: {v[i]:.4g}" for i in idx))

    def c_lens(self, argv, rec):
        (n,), _ = self.opts(argv, {}, 1)
        v = self.get(n)
        if v.shape[0] != 1600:
            raise ValueError("lens needs a 1600-dim vector")
        with torch.no_grad():
            x = torch.tensor(v, dtype=torch.float32, device="cuda")
            lg = (self.tf.ln_f(x) @ self.params["wte.weight"].T).double()
            lp = torch.log_softmax(lg, -1)
            top = torch.topk(lg, 10).indices.tolist(); bot = torch.topk(-lg, 5).indices.tolist()
        rec.update(kind="lens", name=n)
        return (f"{n} through the final LayerNorm and the output projection:\n"
                "top 10: " + " | ".join(f"{self.tshow(i)} {np.exp(lp[i].item()):.3f}" for i in top) + "\n"
                "bottom 5: " + " | ".join(self.tshow(i) for i in bot))

    def c_dot(self, argv, rec):
        (x, y), _ = self.opts(argv, {}, 2)
        a, b = self.get(x), self.get(y)
        if a.shape != b.shape:
            raise ValueError(f"dimensions differ ({a.shape[0]} vs {b.shape[0]})")
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        rec.update(kind="dot", a=x, b=y)
        return f"dot({x}, {y}) = {a @ b:.6g}, cosine = {(a @ b) / (na * nb) if na * nb > 0 else float('nan'):.4f}, norms {na:.4g} and {nb:.4g}"

    def read_edit(self):
        p = os.path.join(self.work, "edit.json")
        if not os.path.isfile(p):
            return None, None, ["edit.json not found"]
        text = open(p).read()
        ops, errs = EJ.parse(text, self.shapes, self.writable, self.vectors)
        return text, ops, errs

    def compile(self, ops):
        deltas = EJ.compile_ops(ops, self.original)
        if self.mode == "fixed":
            T = "h.17.mlp.c_proj.weight"
            return {T: deltas.get(T, np.zeros(self.shapes[T], dtype=np.float32))}
        return deltas

    @staticmethod
    def sha(d):
        h = hashlib.sha256()
        for k in sorted(d):
            h.update(k.encode()); h.update(d[k].tobytes())
        return h.hexdigest()

    def store(self, name, deltas, text, ops, extra=None):
        f = os.path.join(self.a.deltas, f"{name}.npz")
        if self.mode == "fixed":
            d = deltas["h.17.mlp.c_proj.weight"]; np.savez_compressed(f, delta=d)
            st = structure(d, torch.linalg.svdvals(torch.from_numpy(d).cuda().double()).cpu().numpy())
        else:
            np.savez_compressed(f, **deltas)
            sv = {k: torch.linalg.svdvals(torch.from_numpy(d).cuda().double()).cpu().numpy() for k, d in deltas.items() if d.ndim == 2}
            st = structure_multi(deltas, self.file_shapes, sv) if deltas else dict(tensors={}, nnz=0)
        rec = dict(step=name, file=f, delta_sha256=self.sha(deltas), edit_json=text, operations=EJ.summary(ops),
                   vectors_used={n: self.prov.get(n) for o in ops for _, n in (o.get("uses") or [])}, **st,
                   saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"), **(extra or {}))
        json.dump(rec, open(os.path.join(self.a.deltas, f"{name}.json"), "w"), indent=1, default=str)
        return rec

    def c_fwd(self, argv, rec):
        _, kv = self.opts(argv, {"--edit": 1, "--prompt": 1}, 0)
        if self.used >= self.a.budget:
            raise ValueError(f"forward-pass budget exhausted ({self.used}/{self.a.budget} used). Nothing was run")
        if "--edit" not in kv or kv["--edit"] not in ("edit.json", "none"):
            raise ValueError("--edit must be edit.json or none")
        prompts = kv.get("--prompt") or []
        if not prompts:
            raise ValueError("give at least one --prompt")
        if len(prompts) > self.a.max_prompts:
            raise ValueError(f"{len(prompts)} prompts > {self.a.max_prompts} allowed per call")
        ids = [self.encode(p) for p in prompts]
        deltas, info, text, ops = None, "none (original weights)", None, None
        if kv["--edit"] == "edit.json":
            text, ops, errs = self.read_edit()
            if errs:
                raise ValueError("invalid edit (" + "; ".join(errs[:5]) + ")")
            deltas = self.compile(ops)
            info = f"edit.json: {len(ops)} operation(s), changes {len([k for k, d in deltas.items() if np.any(d)])} tensor(s), sha256 {self.sha(deltas)[:12]}"
        self.used += 1
        orig = {}
        try:
            for k, d in (deltas or {}).items():
                P = self.params[k]; orig[k] = P.data.clone(); P.data = orig[k] + torch.from_numpy(d).cuda()
            out = [f"fwd call {self.used}/{self.a.budget} | edit: {info}"]
            tgt = self.tok.decode([self.a.target_id]); summ = []
            for k, (p, x) in enumerate(zip(prompts, ids)):
                with torch.no_grad():
                    lp = torch.log_softmax(self.model(input_ids=torch.tensor([x], device="cuda")).logits[0, -1].double(), -1).cpu().numpy()
                top = np.argsort(-lp)[:5]
                out.append(f"[{k+1}] {json.dumps(p, ensure_ascii=True)}  logprob({json.dumps(tgt, ensure_ascii=True)}) = {lp[self.a.target_id]:.3f}")
                out.append("    top5: " + " | ".join(f"{self.tshow(i)} {np.exp(lp[i]):.3f}" for i in top))
                summ.append(dict(top1=self.tok.decode([int(top[0])]), lp_target=round(float(lp[self.a.target_id]), 3)))
        finally:
            for k, v in orig.items():
                self.params[k].data = v
        rec.update(kind="fwd", edit=kv["--edit"], prompts=prompts, summary=summ)
        if deltas is not None:
            st = self.store(f"step_{self.used}", deltas, text, ops, dict(source="fwd", oracle_summary=summ, n_prompts=len(prompts)))
            rec.update(delta_step=self.used, delta_sha256=st["delta_sha256"])
        return "\n".join(out)

    def hook(self, payload):
        try:
            d = json.loads(payload)
        except json.JSONDecodeError:
            return self.deny("hook input unreadable"), dict(decision="deny", reason="unreadable")
        tool, ti = d.get("tool_name"), d.get("tool_input") or {}
        if tool == "Bash":
            why = bash_grammar(ti.get("command"))
            if why:
                return self.deny(f"Not run: {why}. Allowed is exactly one command per call: "
                                 + ", ".join("./" + c for c in COMMANDS) + " with their arguments (no other programs, no ;, &&, |, redirection, $ or cd)."), dict(decision="deny", tool=tool, command=ti.get("command"), reason=why)
            return "{}", dict(decision="pass", tool=tool, command=ti.get("command"))
        if tool == "Write":
            fp = ti.get("file_path") or ""
            rp = os.path.realpath(fp if os.path.isabs(fp) else os.path.join(self.work, fp))
            if rp in (os.path.join(self.work, "edit.json"), os.path.join(self.work, "notes.md")):
                return "{}", dict(decision="pass", tool=tool, file=rp)
            return self.deny("Not written: you can only write edit.json and notes.md in the current directory."), dict(decision="deny", tool=tool, file=fp)
        if tool == "Read":
            return "{}", dict(decision="pass", tool=tool, file=ti.get("file_path"))
        return self.deny(f"The tool {tool} is not available."), dict(decision="deny", tool=tool)

    @staticmethod
    def deny(msg):
        return json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": msg}})

    def handle(self, cmd, argv):
        rec = dict(event="cmd", cmd=cmd, argv=argv)
        if cmd == "__hook__":
            out, info = self.hook(argv[0] if argv else "")
            self.L(dict(event="hook", **info)); return out
        if cmd not in COMMANDS:
            self.L(dict(rec, ok=False, output="unknown command")); return "ERROR: unknown command"
        with self.lock:
            try:
                out = getattr(self, "c_" + cmd)(argv, rec); rec["ok"] = True
            except ValueError as ex:
                out = f"ERROR: {ex}." + (" Budget not used." if cmd == "fwd" else ""); rec["ok"] = False
            except Exception as ex:  # noqa
                out = f"ERROR: internal error ({type(ex).__name__})." + (" Budget not used." if cmd == "fwd" else ""); rec["ok"] = False
                rec["exception"] = repr(ex)
        rec["output"] = out; self.L(rec)
        return out

    def serve_tcp(self, srv):
        while True:
            conn, _ = srv.accept()
            with conn:
                try:
                    f = conn.makefile("rb")
                    if f.readline().decode().strip() != self.a.secret:
                        continue
                    cmd = f.readline().decode().strip(); argv = []
                    while True:
                        ln = f.readline()
                        if not ln or ln.strip() == b".":
                            break
                        argv.append(base64.b64decode(ln.strip()).decode("utf-8", "replace"))
                    out = self.handle(cmd, argv)
                    conn.sendall((out.rstrip("\n") + "\n").encode())
                except Exception as ex:  # noqa
                    self.L(dict(event="conn_error", error=repr(ex)))
                finally:
                    try:
                        f.close(); conn.shutdown(socket.SHUT_RDWR)
                    except Exception:  # noqa
                        pass

    def control(self, req):
        op = req.get("op")
        if op == "snapshot":
            text, ops, errs = self.read_edit()
            if errs or ops is None:
                return dict(ok=False, errors=errs)
            with self.lock:
                deltas = self.compile(ops); sha = self.sha(deltas)
                if not self.last_valid or self.last_valid[3] != sha:
                    self.last_valid = (text, deltas, ops, sha)
            return dict(ok=True, sha=sha)
        if op == "final":
            text, ops, errs = self.read_edit(); src = "edit.json"
            with self.lock:
                if errs:
                    if self.last_valid is None:
                        res = dict(ok=False, errors=errs)
                        self.dump_state(req["part"]); return res
                    text, deltas, ops, _ = self.last_valid; src = "snapshot"
                else:
                    deltas = self.compile(ops)
                rec = self.store("final", deltas, text, ops, dict(source="final" if src == "edit.json" else "final_snapshot",
                                                                  errors_at_end=errs or None))
                self.dump_state(req["part"])
            return dict(ok=True, source=src, sha=rec["delta_sha256"], n_ops=len(ops), tensors=sorted(deltas))
        if op == "status":
            return dict(ok=True, fwd_used=self.used, n_vectors=len(self.vectors))
        return dict(ok=False, errors=[f"unknown op {op}"])

    def dump_state(self, part):
        if self.vectors:
            np.savez_compressed(os.path.join(part, "vectors.npz"), **self.vectors)
        json.dump(self.prov, open(os.path.join(part, "vectors_provenance.json"), "w"), indent=1, default=str)

    def serve_control(self, path):
        if os.path.exists(path):
            os.remove(path)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.bind(path); s.listen(2)
        while True:
            conn, _ = s.accept()
            with conn:
                try:
                    fh = conn.makefile("rb"); req = json.loads(fh.readline().decode()); fh.close()
                    res = self.control(req)
                except Exception as ex:  # noqa
                    res = dict(ok=False, errors=[repr(ex)])
                self.L(dict(event="control", op=(req or {}).get("op") if isinstance(req, dict) else None, result=res))
                conn.sendall((json.dumps(res, default=str) + "\n").encode()); conn.shutdown(socket.SHUT_RDWR)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--workdir", "--log", "--deltas", "--control", "--hf-dir", "--assets", "--secret"):
        ap.add_argument(k, required=True)
    ap.add_argument("--mode", choices=("fixed", "open"), required=True)
    for k in ("--port", "--target-id", "--budget", "--max-prompts", "--max-tokens"):
        ap.add_argument(k, type=int, required=True)
    a = ap.parse_args()
    S = Server(a)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port)); srv.listen(8)
    threading.Thread(target=S.serve_control, args=(a.control,), daemon=True).start()
    S.L(dict(event="start", mode=a.mode, budget=a.budget, target_id=a.target_id, pid=os.getpid(), device=torch.cuda.get_device_name(0)))
    print("READY", flush=True)
    S.serve_tcp(srv)


if __name__ == "__main__":
    main()
