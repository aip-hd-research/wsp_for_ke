"""./fwd oracle of Experiments 1 and 2: the server outside the sandbox answers one JSON request per connection on a unix socket.
  request {"edit"|"edit_path": ..., "edit_name": str, "prompts": [str, ...]}  ->  {"ok": bool, "text": str}"""
import json, os, socket, time

import numpy as np


def show(s):
    return json.dumps(s, ensure_ascii=True)


class Budget:
    def __init__(self, budget, max_prompts, max_tokens):
        self.budget, self.max_prompts, self.max_tokens, self.used = budget, max_prompts, max_tokens, 0

    def check(self, prompts, tok):
        """-> (token ids, None) or (None, error text)."""
        if self.used >= self.budget:
            return None, f"ERROR: forward-pass budget exhausted ({self.used}/{self.budget} used). Nothing was run."
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p for p in prompts):
            return None, "ERROR: need a non-empty list of non-empty prompt strings. Budget not used."
        if len(prompts) > self.max_prompts:
            return None, f"ERROR: {len(prompts)} prompts > {self.max_prompts} allowed per call. Budget not used."
        ids = [tok.encode(p).ids for p in prompts]
        long = [i + 1 for i, x in enumerate(ids) if len(x) > self.max_tokens]
        if long:
            return None, f"ERROR: prompt(s) {long} longer than {self.max_tokens} tokens. Budget not used."
        return ids, None


def report(tok, prompts, lps, target_id, used, budget, info):
    out = [f"fwd call {used}/{budget} | edit: {info}"]
    tgt = tok.decode([target_id]); summary = []
    for k, (p, lp) in enumerate(zip(prompts, lps)):
        top = np.argsort(-lp)[:5]
        out.append(f"[{k+1}] {show(p)}  logprob({show(tgt)}) = {lp[target_id]:.3f}")
        out.append("    top5: " + " | ".join(f"{show(tok.decode([int(i)]))} {np.exp(lp[i]):.3f}" for i in top))
        summary.append(dict(top1=tok.decode([int(top[0])]), lp_target=round(float(lp[target_id]), 3)))
    return "\n".join(out), summary


def serve(sock, log, handle, start_rec):
    """handle(req) -> (ok, text, log_fields). Prints READY once the socket listens."""
    logf = open(log, "a", buffering=1)

    def L(rec):
        rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%S"); logf.write(json.dumps(rec) + "\n"); logf.flush(); os.fsync(logf.fileno())

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    if os.path.exists(sock):
        os.remove(sock)
    srv.bind(sock); srv.listen(4)
    L(dict(event="start", pid=os.getpid(), **start_rec))
    print("READY", flush=True)
    while True:
        conn, _ = srv.accept()
        with conn:
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = conn.recv(1 << 20)
                if not chunk:
                    break
                buf += chunk
            extra = {}
            try:
                req = json.loads(buf.decode())
                ok, text, extra = handle(req)
            except Exception as ex:  # noqa
                req, ok, text = None, False, f"ERROR: bad request ({type(ex).__name__}: {ex}). Budget not used."
            L(dict(event="call", ok=ok, edit_name=(req or {}).get("edit_name"), prompts=(req or {}).get("prompts"), output=text, **(extra or {})))
            conn.sendall((json.dumps(dict(ok=ok, text=text)) + "\n").encode())
