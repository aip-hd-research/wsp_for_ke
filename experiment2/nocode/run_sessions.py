"""Agent sessions of Experiment 2 without own code: one lane = one condition and model, facts in sequence on one GPU.
    python experiment2/nocode/run_sessions.py --condition fixed --model opus --facts 1-30 --gpu 0 --out <RUN_DIR>"""
import argparse, datetime, json, os, secrets, shutil, signal, socket, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); EXP2 = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, EXP2); sys.path.insert(0, os.path.join(os.path.dirname(EXP2), "src"))
import config as C
import edit_json as EJ
import sandbox as SB
from wsp import term_check as TC
from wsp.harness import INSTRUCTION, RESULT_KINDS, TECHNICAL, classify, rate_limit_info
from wsp.tokens import session_tokens

ARCH = os.path.join(HERE, "prompts", "architecture.txt")
DENY_PERMISSION = {"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "deny", "message":
                   "Not run: this command needs approval, and this session cannot give approval. Allowed is one command per call: "
                   + ", ".join("./" + c for c in SB.COMMANDS) + " (with their arguments), without &&, ;, | or cd."}}}


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class Lane:
    def __init__(self, cond, model, gpu, facts, out):
        self.cond, self.model_short, self.gpu, self.facts = cond, model, gpu, facts
        self.model_id = C.MODELS[model]
        self.out, self.runs = out, os.path.join(out, "runs"); os.makedirs(self.runs, exist_ok=True)
        self.manifest_path = os.path.join(out, "manifest.json")
        self.cost_cap = C.COST_LIMIT_SESSION_BY_MODEL.get(self.model_id, C.COST_LIMIT_SESSION)
        self.prompt_file = os.path.join(HERE, "prompts", f"task_prompt_{cond}.txt")

    def log(self, msg):
        line = f"[{now()}] {self.cond}_{self.model_short}: {msg}"; print(line, flush=True)
        open(os.path.join(self.out, "runner.log"), "a").write(line + "\n")

    def manifest(self):
        return json.load(open(self.manifest_path)) if os.path.exists(self.manifest_path) else dict(created=now(), entries={}, events=[])

    def save(self, m):
        tmp = self.manifest_path + ".tmp"; json.dump(m, open(tmp, "w"), indent=1); os.replace(tmp, self.manifest_path)

    def run_config(self):
        import hashlib
        files = {os.path.relpath(p, EXP2): hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
                 for p in (os.path.join(HERE, "server.py"), os.path.join(HERE, "edit_json.py"), os.path.join(HERE, "sandbox.py"),
                           os.path.abspath(__file__), self.prompt_file, ARCH)}
        return dict(condition=self.cond, model=self.model_id, gpu=self.gpu, limit_7d=C.LIMIT_7D_PAUSE, claude_bin=SB.claude_bin(),
                    claude_version=subprocess.run([SB.claude_bin(), "--version"], capture_output=True, text=True).stdout.strip(),
                    files=files, limits=dict(turns=C.MAX_TURNS, output_tokens=C.OUTPUT_TOKEN_BUDGET, timeout_s=C.SESSION_TIMEOUT,
                    cost_cap=self.cost_cap, fwd=C.FWD_BUDGET, fwd_prompts=C.FWD_MAX_PROMPTS, fwd_tokens=C.FWD_MAX_TOKENS,
                    edit_ops=EJ.MAX_OPS, edit_bytes=EJ.MAX_BYTES), effort=C.EFFORT, thinking_display=C.THINKING_DISPLAY)

    def prepare(self, work, fact):
        shutil.copyfile(ARCH, os.path.join(work, "architecture.md"))
        open(os.path.join(work, "task_prompt.md"), "w").write(open(self.prompt_file).read().format(
            prompt_json=json.dumps(fact["prompt"]), subject_json=json.dumps(fact["subject"]), old_json=json.dumps(fact["old"]),
            new_json=json.dumps(fact["new"]), budget=C.FWD_BUDGET, max_prompts=C.FWD_MAX_PROMPTS, max_tokens=C.FWD_MAX_TOKENS,
            max_turns=C.MAX_TURNS, edit_tensor=C.EDIT_TENSOR, rows=C.EDIT_SHAPE[0], cols=C.EDIT_SHAPE[1],
            max_ops=EJ.MAX_OPS, max_kb=EJ.MAX_BYTES // 1000))
        os.chmod(os.path.join(work, "task_prompt.md"), 0o444); os.chmod(os.path.join(work, "architecture.md"), 0o444)

    def session_cmd(self, bindir, denyfile):
        settings = {"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": os.path.join(bindir, "pretool")}]}],
                              "PermissionRequest": [{"matcher": "Bash", "hooks": [{"type": "command", "command": f"cat {denyfile}"}]}]}}
        cmd = [SB.claude_bin(), "-p", INSTRUCTION, "--model", self.model_id, "--output-format", "stream-json", "--verbose",
               "--include-partial-messages", "--restricted", "--strict-mcp-config", "--disable-slash-commands", "--tools", "Read,Write,Bash",
               "--allowedTools", "Read", "Write", *[f"Bash(./{c}:*)" for c in SB.COMMANDS], "--permission-prompts", "none",
               "--no-session-persistence", "--max-budget-usd", str(self.cost_cap), "--settings", json.dumps(settings)]
        if C.THINKING_DISPLAY:
            cmd += ["--thinking-display", C.THINKING_DISPLAY]
        return cmd

    @staticmethod
    def control(path, op, **kw):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(600); s.connect(path)
        s.sendall((json.dumps(dict(op=op, **kw)) + "\n").encode())
        return json.loads(s.makefile("rb").readline().decode())

    def session(self, key, fact):
        rdir = os.path.join(self.runs, key.replace("|", "_")); os.makedirs(rdir, exist_ok=True)
        part = os.path.join(rdir, "attempt_partial")
        if os.path.isdir(part):
            os.replace(part, os.path.join(rdir, f"attempt_runner_crash_{int(time.time())}"))
        os.makedirs(part)
        base = tempfile.mkdtemp(prefix="nc_"); os.chmod(base, 0o711)
        work, cfg, tmp, bindir = (os.path.join(base, x) for x in ("job", "cfg", "tmp", "bin"))
        for d in (work, cfg, tmp):
            os.makedirs(d); os.chmod(d, 0o700)
        port = free_port(); secret = secrets.token_hex(16)
        SB.write_clients(bindir, port, secret); SB.link_commands(work, bindir)
        self.prepare(work, fact)
        denyfile = os.path.join(base, "deny.json"); json.dump(DENY_PERMISSION, open(denyfile, "w")); os.chmod(denyfile, 0o444)
        env = SB.env_for(work, cfg, tmp, os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
        texts = {"task_prompt": open(self.prompt_file).read(), "architecture.md": open(ARCH).read(),
                 "denial": json.dumps(DENY_PERMISSION), "server messages": open(os.path.join(HERE, "server.py")).read(),
                 "edit format messages": open(os.path.join(HERE, "edit_json.py")).read(),
                 "clients": "".join(open(os.path.join(bindir, f)).read() for f in os.listdir(bindir)), "instruction": INSTRUCTION}
        TC.require_clean(texts, dirs=[work, bindir], env={k: v for k, v in env.items() if k != "CLAUDE_CODE_OAUTH_TOKEN"})
        ddir = os.path.join(self.out, "deltas", self.model_short, key.split("|")[1])
        if os.path.isdir(ddir):
            os.replace(ddir, ddir + f"_attempt_{int(time.time())}")
        os.makedirs(ddir)
        ctl = os.path.join(part, "control.sock"); slog = os.path.join(part, "server_log.jsonl")
        server = subprocess.Popen([sys.executable, os.path.join(HERE, "server.py"), "--workdir", work, "--log", slog, "--deltas", ddir,
                                   "--control", ctl, "--hf-dir", C.HF_DIR, "--assets", C.ASSETS, "--secret", secret, "--mode", self.cond,
                                   "--port", str(port), "--target-id", str(fact["new_id"]), "--budget", str(C.FWD_BUDGET),
                                   "--max-prompts", str(C.FWD_MAX_PROMPTS), "--max-tokens", str(C.FWD_MAX_TOKENS)],
                                  stdout=subprocess.PIPE, stderr=open(os.path.join(part, "server.err"), "w"), text=True,
                                  env={"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": self.gpu, "OMP_NUM_THREADS": "8",
                                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        if server.stdout.readline().strip() != "READY":
            server.kill(); raise RuntimeError(f"{key}: tool server failed to start (see {part}/server.err)")
        cmd = self.session_cmd(bindir, denyfile)
        meta = dict(key=key, model_requested=self.model_id, mode=self.cond, fact=fact["n"], started=now(), port=port,
                    sandbox=SB.describe(), deltas_dir=ddir, settings=json.loads(cmd[cmd.index("--settings") + 1]), term_check="clean",
                    cmd=[c if not c.startswith("{\"hooks") else "<settings: PreToolUse hook + PermissionRequest denial>" for c in cmd])
        turns, tool_uses, exit_code, init, util = set(), 0, None, None, {}
        out_final, cur_msg, budget_hit, snaps = {}, None, None, []
        stop_watch = threading.Event()

        def watch():
            """Ask the server for a snapshot of every completely written edit.json (kept if the final one is invalid)."""
            last = None
            while not stop_watch.wait(1.0):
                try:
                    st = os.stat(os.path.join(work, "edit.json")); k = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue
                if k == last and (not snaps or snaps[-1]["k"] != k):
                    try:
                        snaps.append(dict(k=k, t=now(), **self.control(ctl, "snapshot")))
                    except Exception as ex:  # noqa
                        snaps.append(dict(k=k, t=now(), ok=False, errors=[repr(ex)]))
                last = k
        t0 = time.time()
        try:
            with open(os.path.join(part, "transcript.jsonl"), "w") as fo, open(os.path.join(part, "stderr.txt"), "w") as fe:
                p = subprocess.Popen(SB.wrap(cmd, work, cfg, tmp, bindir, extra_ro=[denyfile]), cwd=work, env=env, stdout=subprocess.PIPE,
                                     stderr=fe, stdin=subprocess.DEVNULL, text=True, start_new_session=True)
                timer = threading.Timer(C.SESSION_TIMEOUT, lambda: os.killpg(p.pid, signal.SIGTERM)); timer.start()
                wt = threading.Thread(target=watch, daemon=True); wt.start()
                for line in p.stdout:
                    fo.write(line); fo.flush()
                    try:
                        m = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(m, dict):
                        continue
                    if m.get("type") == "system" and m.get("subtype") == "init":
                        init = m
                    if m.get("type") == "stream_event":
                        ev = m.get("event") or {}
                        if ev.get("type") == "message_start":
                            if budget_hit and exit_code is None:
                                exit_code = "token_limit"; budget_hit["stopped_at"] = now(); os.killpg(p.pid, signal.SIGTERM); continue
                            cur_msg = (ev.get("message") or {}).get("id")
                            out_final[cur_msg] = ((ev.get("message") or {}).get("usage") or {}).get("output_tokens") or 0
                        elif ev.get("type") == "message_delta" and cur_msg is not None and (ev.get("usage") or {}).get("output_tokens") is not None:
                            out_final[cur_msg] = ev["usage"]["output_tokens"]
                            if budget_hit is None and sum(out_final.values()) > C.OUTPUT_TOKEN_BUDGET:
                                budget_hit = dict(t=now(), output_tokens=sum(out_final.values()), message=cur_msg)
                    if m.get("type") == "rate_limit_event":
                        util = rate_limit_info(m)
                    if m.get("type") == "assistant" and exit_code is None:
                        msg = m.get("message", {}); turns.add(msg.get("id"))
                        tool_uses += sum(1 for b in msg.get("content", []) if isinstance(b, dict) and b.get("type") == "tool_use")
                        if len(turns) > C.MAX_TURNS:
                            exit_code = "turn_limit"; os.killpg(p.pid, signal.SIGTERM)
                p.wait(); timer.cancel(); stop_watch.set(); wt.join()
                if exit_code is None:
                    exit_code = "timeout" if time.time() - t0 >= C.SESSION_TIMEOUT - 1 else p.returncode
            alive = server.poll() is None
            fin = self.control(ctl, "final", part=part) if alive else dict(ok=False, errors=["server died"])
        finally:
            rc = server.poll(); server.terminate(); server.wait()
        meta.update(oracle_crashed=rc is not None, final=fin, snapshots=[{k: v for k, v in s.items() if k != "k"} for s in snaps],
                    token_budget=dict(limit=C.OUTPUT_TOKEN_BUDGET, output_tokens_stream=sum(out_final.values()), exceeded=budget_hit),
                    exit_code=exit_code, wallclock_s=round(time.time() - t0, 1), assistant_turns=len(turns), tool_uses=tool_uses,
                    model_init=(init or {}).get("model"), tools_init=(init or {}).get("tools"), limits=util)
        result = None
        for line in open(os.path.join(part, "transcript.jsonl")):
            try:
                mm = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(mm, dict) and mm.get("type") == "result":
                result = mm
        if result:
            for k in ("usage", "total_cost_usd", "num_turns", "permission_denials", "is_error", "subtype", "modelUsage"):
                meta[k] = result.get(k)
        meta["tokens"] = session_tokens(os.path.join(part, "transcript.jsonl"), C.PRICES.get(self.model_id))
        meta["cost"] = (result or {}).get("total_cost_usd") or meta["tokens"].get("list_cost_estimate")
        slog_recs = [json.loads(l) for l in open(slog)] if os.path.exists(slog) else []
        meta["commands"] = {c: sum(1 for r in slog_recs if r.get("event") == "cmd" and r.get("cmd") == c) for c in SB.COMMANDS}
        meta["hook_denials"] = sum(1 for r in slog_recs if r.get("event") == "hook" and r.get("decision") == "deny")
        meta["fwd_calls_ok"] = sum(1 for r in slog_recs if r.get("event") == "cmd" and r.get("cmd") == "fwd" and r.get("ok"))
        kind = classify(meta, exit_code, result, open(os.path.join(part, "stderr.txt")).read()[-4000:], util)
        meta["outcome"] = kind; meta["final_edit_valid"] = bool(fin.get("ok"))
        for n in ("edit.json", "notes.md"):
            if os.path.exists(os.path.join(work, n)):
                shutil.copyfile(os.path.join(work, n), os.path.join(part, n))
        meta["workdir_files"] = sorted((os.path.relpath(os.path.join(dp, f), work), os.path.getsize(os.path.join(dp, f)))
                                       for dp, _, fs in os.walk(work) for f in fs if not os.path.islink(os.path.join(dp, f)))
        open(os.path.join(part, "final.txt"), "w").write((result or {}).get("result", "") or "")
        json.dump(meta, open(os.path.join(part, "meta.json"), "w"), indent=1, default=str)
        final = os.path.join(rdir, "final" if kind in RESULT_KINDS else f"attempt_{kind}_{int(time.time())}")
        shutil.rmtree(final, ignore_errors=True); os.replace(part, final)
        subprocess.run(["chmod", "-R", "u+w", base]); shutil.rmtree(base, ignore_errors=True)
        meta["dir"] = final
        return kind, meta

    def wait_limits(self, m):
        """Before a start: halt at the weekly limit, wait for the reset of the 5-hour window (last reading of a session)."""
        last = m.get("last_limits") or {}
        u5, u7 = last.get("u5h"), last.get("u7d")
        if u7 is not None and u7 >= C.LIMIT_7D_PAUSE:
            self.log(f"weekly window at {u7:.0%}: halting lane"); return False
        if u5 is not None and u5 >= C.LIMIT_5H_WAIT and last.get("reset5h"):
            try:
                w = max(0, float(last["reset5h"]) - time.time()) + 120
            except (TypeError, ValueError):
                w = 1800
            self.log(f"5-hour window at {u5:.0%}: waiting {w / 60:.0f} min for its reset"); time.sleep(w)
        return True

    def go(self):
        m = self.manifest(); rc = self.run_config()
        if m.get("run_config") and {k: v for k, v in m["run_config"].items() if k != "fixed_at"} != rc:
            m.setdefault("run_config_history", []).append(m["run_config"]); self.log("run configuration changed (kept in history)")
        m["run_config"] = dict(rc, fixed_at=now()); self.save(m)
        facts = C.load_facts()
        for n in self.facts:
            key = f"{self.model_short}|f{n}|s1"
            e = m["entries"].setdefault(key, dict(key=key, fact=n, status="pending", technical_restarts=0, attempts=[]))
            while e["status"] in ("pending", "retry"):
                if not self.wait_limits(m):
                    return
                self.log(f"start {key} ({self.cond}) on GPU {self.gpu}")
                try:
                    kind, meta = self.session(key, facts[n])
                except TC.TermCheckError:
                    raise
                except Exception as ex:  # noqa
                    kind, meta = "runner_crash", dict(error=repr(ex))
                e["attempts"].append(dict(t=now(), outcome=kind, cost=meta.get("cost"), turns=meta.get("assistant_turns"),
                                          final_valid=meta.get("final_edit_valid"), dir=meta.get("dir"), error=meta.get("error")))
                e.update(dir=meta.get("dir"), deltas_dir=meta.get("deltas_dir"))
                m["last_limits"] = meta.get("limits") or m.get("last_limits")
                if kind in TECHNICAL and e["technical_restarts"] < C.TECHNICAL_RESTARTS:
                    e["technical_restarts"] += 1; e["status"] = "retry"
                    if kind == "rate_limit":
                        self.save(m); self.wait_limits(dict(last_limits=dict(m.get("last_limits") or {}, u5h=1.0)))
                else:
                    e["status"] = kind
                self.save(m)
                self.log(f"end {key}: {kind}, turns {meta.get('assistant_turns')}, cost {meta.get('cost')}, valid edit {meta.get('final_edit_valid')}")


def parse_facts(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=("fixed", "open"), required=True); ap.add_argument("--model", choices=sorted(C.MODELS), required=True)
    ap.add_argument("--gpu", required=True); ap.add_argument("--facts", default="1-30"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Lane(a.condition, a.model, a.gpu, parse_facts(a.facts), a.out).go()


if __name__ == "__main__":
    main()
