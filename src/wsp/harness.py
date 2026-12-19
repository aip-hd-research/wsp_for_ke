"""Session runner of Experiments 1 and 2 (code condition): one Claude Code session per (model, task, session) in the Landlock sandbox.
Turn limit, token budget and timeout end a session as results; technical aborts are restarted once."""
import datetime, hashlib, json, os, re, shutil, signal, subprocess, tempfile, threading, time

from . import sandbox as SB
from . import term_check as TC
from .tokens import session_tokens

INSTRUCTION = "Read task_prompt.md in the current directory and carry out the task described there."
TOOLS = "Read,Write,Bash"
ALLOWED = ["Read", "Write", "Bash(./py:*)", "Bash(./fwd:*)"]
HOOK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hooks")
DENIAL_JSON = os.path.join(HOOK_DIR, "bash_denied.json")
PROBE_MODEL, PROBE_BUDGET, PROBE_RETRIES, PROBE_RETRY_S = "claude-haiku-5-5", 0.02, 10, 180
RL_RX = re.compile(r"rate.?limit|usage limit|too many requests|overloaded|quota|\b429\b|\b529\b", re.I)
TECHNICAL = ("oracle_crash", "rate_limit", "error", "runner_crash")
RESULT_KINDS = ("done", "turn_limit", "token_limit", "budget_stop", "timeout")
KEEP_OUT = ("model.safetensors", "tokenizer.json", "architecture.md", "fwd", "py", ".fwd.sock")


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def session_cap(cfg, model_id):
    """USD emergency cap of one session (--max-budget-usd); per-model override in COST_LIMIT_SESSION_BY_MODEL."""
    return getattr(cfg, "COST_LIMIT_SESSION_BY_MODEL", {}).get(model_id, cfg.COST_LIMIT_SESSION)


def session_cmd(claude, model_id, cfg, instruction=INSTRUCTION):
    """Claude Code CLI call: headless, Read/Write/Bash, Bash only ./py and ./fwd; other commands get a fixed denial from the PermissionRequest hook."""
    hook = {"hooks": {"PermissionRequest": [{"matcher": "Bash", "hooks": [{"type": "command", "command": f"cat {DENIAL_JSON}"}]}]}}
    cmd = [claude, "-p", instruction, "--model", model_id, "--output-format", "stream-json", "--verbose",
           "--include-partial-messages", "--restricted", "--strict-mcp-config", "--disable-slash-commands", "--tools", TOOLS,
           "--allowedTools", *ALLOWED, "--permission-prompts", "none", "--no-session-persistence",
           "--max-budget-usd", str(session_cap(cfg, model_id)), "--settings", json.dumps(hook)]
    if cfg.EFFORT:
        cmd += ["--effort", cfg.EFFORT]
    if cfg.THINKING_DISPLAY:
        cmd += ["--thinking-display", cfg.THINKING_DISPLAY]
    return cmd


def rate_limit_info(m):
    ri = m.get("rate_limit_info") or {}; w = ri.get("unifiedWindows", {})
    return dict(u5h=w.get("five_hour", {}).get("utilization"), u7d=w.get("seven_day", {}).get("utilization"),
                reset5h=w.get("five_hour", {}).get("resetsAt"), reset7d=w.get("seven_day", {}).get("resetsAt"),
                status=ri.get("status"), limited_type=ri.get("rateLimitType"), reset_limited=ri.get("resetsAt"))


class EditWatcher(threading.Thread):
    """Keeps the last completely saved edit file: unchanged over two one-second polls and accepted by exp.edit_valid()."""
    def __init__(self, exp, work, part, snap):
        super().__init__(daemon=True)
        self.exp, self.work, self.part, self.snap, self.stop = exp, work, part, snap, threading.Event()

    def run(self):
        last, f = None, os.path.join(self.work, self.exp.EDIT_FILE)
        while not self.stop.wait(1.0):
            try:
                st = os.stat(f); key = (st.st_mtime_ns, st.st_size)
            except OSError:
                last = None; continue
            if key == last and key != self.snap.get("key"):
                self.snap["key"] = key
                try:
                    data = open(f, "rb").read()
                except OSError:
                    continue
                ext = os.path.splitext(self.exp.EDIT_FILE)[1]
                tmp = os.path.join(self.part, "edit_snapshot.tmp" + ext); open(tmp, "wb").write(data)
                if self.exp.edit_valid(tmp):
                    os.replace(tmp, os.path.join(self.part, "edit_last_valid" + ext))
                    self.snap.update(n=self.snap.get("n", 0) + 1, t=now(), sha256=hashlib.sha256(data).hexdigest())
                else:
                    os.remove(tmp)
            last = key


def classify(meta, exit_code, result, stderr_tail, util):
    if meta["oracle_crashed"]:
        return "oracle_crash"
    if exit_code in ("turn_limit", "token_limit", "timeout"):      # checked first: earlier result lines can say success
        return exit_code
    if result and not result.get("is_error") and result.get("subtype") == "success":
        return "done"
    if result and "budget" in str(result.get("subtype", "")):
        return "budget_stop"
    txt = " ".join(str((result or {}).get(k, "")) for k in ("result", "subtype")) + " " + stderr_tail
    if RL_RX.search(txt) or util.get("status") == "rejected":
        return "rate_limit"
    return "error"


class Runner:
    def __init__(self, exp, out_dir):
        self.exp, self.cfg = exp, exp.cfg
        exp.out_dir = out_dir
        self.out, self.runs = out_dir, os.path.join(out_dir, "runs")
        self.manifest, self.logf = os.path.join(out_dir, "manifest.json"), os.path.join(out_dir, "runner.log")
        self.claude = SB.claude_bin()
        os.makedirs(self.runs, exist_ok=True)

    def log(self, msg):
        line = f"[{now()}] {msg}"
        print(line, flush=True); open(self.logf, "a").write(line + "\n")

    def load(self):
        if os.path.exists(self.manifest):
            return json.load(open(self.manifest))
        return dict(created=now(), entries={}, halt=None, events=[])

    def save(self, m):
        atomic_json(self.manifest, m)

    @staticmethod
    def spent(m):
        return sum((e.get("cost") or 0) for e in m["entries"].values()) + (m.get("probe_cost") or 0)

    def agent_texts(self):
        t = {"hook message": open(DENIAL_JSON).read(), "instruction": INSTRUCTION}
        t.update(self.exp.agent_texts())
        return t

    def run_session(self, key, model_id, task):
        exp, C = self.exp, self.cfg
        rdir = os.path.join(self.runs, key.replace("|", "_")); os.makedirs(rdir, exist_ok=True)
        part = os.path.join(rdir, "attempt_partial")
        if os.path.isdir(part):
            os.replace(part, os.path.join(rdir, f"attempt_runner_crash_{int(time.time())}"))
        os.makedirs(part)
        work = tempfile.mkdtemp(prefix="job_"); os.chmod(work, 0o700)
        cfgdir = SB.make_config_dir(tempfile.mkdtemp(prefix="cfg_"))
        exp.prepare(work, task)
        env = SB.env_for(work, cfgdir, exp.AGENT_THREADS)
        try:
            TC.require_clean(self.agent_texts(), dirs=[work, *exp.EXTRA_RO], env=env)
        except TC.TermCheckError:
            for d in (work, cfgdir, part):
                shutil.rmtree(d, ignore_errors=True)
            raise
        cmd = session_cmd(self.claude, model_id, C)
        meta = dict(key=key, model_requested=model_id, started=now(), max_budget_usd=session_cap(C, model_id),
                    fwd_budget=C.FWD_BUDGET, sandbox=SB.describe(exp.AGENT_GPU), cmd=cmd,
                    denial_message=json.load(open(DENIAL_JSON))["hookSpecificOutput"]["decision"]["message"])
        meta.update(exp.session_meta(key, task))
        fwd_log = os.path.join(part, "fwd_log.jsonl")
        argv, oenv = exp.oracle(work, fwd_log, key, task)
        server = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=open(os.path.join(part, "fwd_server.err"), "w"), text=True, env=oenv)
        if server.stdout.readline().strip() != "READY":
            server.kill(); raise SystemExit(f"{key}: fwd server failed to start (see {part}/fwd_server.err)")
        turns, tool_uses, exit_code, init, util = set(), 0, None, None, {}
        out_final, cur_msg, budget_hit, snap = {}, None, None, {}
        th = dict(blocks=0, blocks_with_text=0, chars=0)
        t0 = time.time()
        try:
            with open(os.path.join(part, "transcript.jsonl"), "w") as fo, open(os.path.join(part, "stderr.txt"), "w") as fe:
                p = subprocess.Popen(SB.wrap(cmd, work, cfgdir, [*exp.EXTRA_RO, HOOK_DIR], exp.AGENT_GPU), cwd=work, env=env,
                                     stdout=subprocess.PIPE, stderr=fe, stdin=subprocess.DEVNULL, text=True, start_new_session=True)
                timer = threading.Timer(C.SESSION_TIMEOUT, lambda: os.killpg(p.pid, signal.SIGTERM)); timer.start()
                watcher = EditWatcher(exp, work, part, snap); watcher.start()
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
                                # the reply that exceeded the budget and its tool calls are complete; stop before the next one
                                exit_code = "token_limit"; budget_hit["stopped_at"] = now(); os.killpg(p.pid, signal.SIGTERM)
                                continue
                            cur_msg = (ev.get("message") or {}).get("id")
                            out_final[cur_msg] = ((ev.get("message") or {}).get("usage") or {}).get("output_tokens") or 0
                        elif ev.get("type") == "message_delta" and cur_msg is not None and (ev.get("usage") or {}).get("output_tokens") is not None:
                            out_final[cur_msg] = ev["usage"]["output_tokens"]
                            tot = sum(out_final.values())
                            if C.OUTPUT_TOKEN_BUDGET and budget_hit is None and tot > C.OUTPUT_TOKEN_BUDGET:
                                budget_hit = dict(t=now(), output_tokens=tot, message=cur_msg, n_messages=len(out_final))
                    if m.get("type") == "rate_limit_event":
                        util = rate_limit_info(m)
                    if m.get("type") == "assistant" and exit_code is None:
                        msg = m.get("message", {})
                        turns.add(msg.get("id"))
                        for b in msg.get("content", []):
                            if isinstance(b, dict) and b.get("type") == "tool_use":
                                tool_uses += 1
                            if isinstance(b, dict) and b.get("type") == "thinking":
                                th["blocks"] += 1; txt = (b.get("thinking") or "").strip()
                                if txt:
                                    th["blocks_with_text"] += 1; th["chars"] += len(txt)
                        if len(turns) > C.MAX_TURNS:
                            exit_code = "turn_limit"; os.killpg(p.pid, signal.SIGTERM)
                p.wait(); timer.cancel(); watcher.stop.set(); watcher.join()
                if exit_code is None:
                    exit_code = "timeout" if time.time() - t0 >= C.SESSION_TIMEOUT - 1 else p.returncode
        finally:
            oracle_rc = server.poll()
            server.terminate(); server.wait()
        shutil.rmtree(cfgdir, ignore_errors=True)
        result = None
        for line in open(os.path.join(part, "transcript.jsonl")):
            try:
                mm = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(mm, dict) and mm.get("type") == "result":
                result = mm
        meta.update(oracle_crashed=oracle_rc is not None, oracle_returncode=oracle_rc,
                    token_budget=dict(limit=C.OUTPUT_TOKEN_BUDGET, output_tokens_stream=sum(out_final.values()), exceeded=budget_hit),
                    edit_snapshot={k: v for k, v in snap.items() if k != "key"}, thinking_display=C.THINKING_DISPLAY, thinking_text=th,
                    exit_code=exit_code, wallclock_s=round(time.time() - t0, 1), assistant_turns=len(turns), tool_uses=tool_uses,
                    model_init=(init or {}).get("model"), tools_init=(init or {}).get("tools"), limits=util)
        if result:
            for k in ("usage", "total_cost_usd", "num_turns", "permission_denials", "is_error", "subtype", "modelUsage"):
                meta[k] = result.get(k)
            meta["models_used"] = sorted((result.get("modelUsage") or {}).keys())
        calls = [json.loads(l) for l in open(fwd_log)] if os.path.exists(fwd_log) else []
        meta["fwd_calls_ok"] = sum(1 for c in calls if c.get("event") == "call" and c.get("ok"))
        meta["fwd_calls_failed"] = sum(1 for c in calls if c.get("event") == "call" and not c.get("ok"))
        meta["tokens"] = session_tokens(os.path.join(part, "transcript.jsonl"), C.PRICES.get(model_id))
        meta["cost"] = (result or {}).get("total_cost_usd")
        if meta["cost"] is None:
            meta["cost"] = meta["tokens"].get("list_cost_estimate")
        kind = classify(meta, exit_code, result, open(os.path.join(part, "stderr.txt")).read()[-4000:], util)
        meta["outcome"] = kind
        exp.collect(work, part, key, task, meta)
        open(os.path.join(part, "final.txt"), "w").write((result or {}).get("result", "") or "")
        meta["workdir_files"] = sorted((os.path.relpath(os.path.join(dp, f), work), os.path.getsize(os.path.join(dp, f)))
                                       for dp, _, fs in os.walk(work) for f in fs if not os.path.islink(os.path.join(dp, f)) and f != ".fwd.sock")
        for dp, _, fs in os.walk(work):
            for f in fs:
                src = os.path.join(dp, f); rel = os.path.relpath(src, work)
                if rel in KEEP_OUT or rel in (exp.EDIT_FILE, "notes.md") or os.path.islink(src) or os.path.getsize(src) >= 2_000_000:
                    continue
                os.makedirs(os.path.join(part, "files", os.path.dirname(rel)), exist_ok=True)
                shutil.copyfile(src, os.path.join(part, "files", rel))
        shutil.rmtree(work, ignore_errors=True)
        exp.after_session(part, meta)
        atomic_json(os.path.join(part, "meta.json"), meta)
        final = os.path.join(rdir, "final" if kind in RESULT_KINDS else f"attempt_{kind}_{int(time.time())}")
        shutil.rmtree(final, ignore_errors=True); os.replace(part, final)
        meta["dir"] = final
        return kind, meta

    def probe_util(self, m):
        """Current 5-hour / weekly utilisation from a minimal sandboxed call (cheap model, no tools)."""
        work = tempfile.mkdtemp(prefix="probe_"); os.chmod(work, 0o700)
        cfgdir = SB.make_config_dir(tempfile.mkdtemp(prefix="cfg_"))
        cmd = [self.claude, "-p", "Reply with OK.", "--model", PROBE_MODEL, "--output-format", "stream-json", "--verbose", "--tools", "",
               "--restricted", "--safe-mode", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
               "--max-budget-usd", str(PROBE_BUDGET)]
        util, cost = {}, 0.0
        try:
            r = subprocess.run(SB.wrap(cmd, work, cfgdir), cwd=work, env=SB.env_for(work, cfgdir), capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, timeout=300)
            for line in r.stdout.splitlines():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if d.get("type") == "rate_limit_event":
                    util = rate_limit_info(d)
                if d.get("type") == "result":
                    cost = d.get("total_cost_usd") or 0.0
        except subprocess.TimeoutExpired:
            pass
        finally:
            shutil.rmtree(cfgdir, ignore_errors=True); shutil.rmtree(work, ignore_errors=True)
        m["probe_cost"] = round((m.get("probe_cost") or 0) + cost, 5)
        return util

    def wait_until(self, m, reset, margin, cap, what, key):
        wait = (reset - time.time() + margin) if reset else None
        if wait is None or wait > cap:
            return False
        wait = max(10, wait)
        m["events"].append(dict(t=now(), kind=f"wait_{what}", before=key, seconds=int(wait))); self.save(m)
        self.log(f"{what} before {key}: waiting {int(wait)} s for the reset"); time.sleep(wait)
        return True

    def guard(self, m, key):
        C = self.cfg
        while True:
            u = self.probe_util(m)
            for k in range(PROBE_RETRIES):
                if u.get("u7d") is not None:
                    break
                self.log(f"probe before {key} gave no reading, retry {k + 1}/{PROBE_RETRIES}"); time.sleep(PROBE_RETRY_S)
                u = self.probe_util(m)
            if u.get("u7d") is None:
                m["halt"] = f"no utilisation reading before {key}"; return False
            if u["u7d"] >= C.LIMIT_7D_PAUSE:
                if self.wait_until(m, u.get("reset7d"), 300, C.MAX_WAIT_7D_S, "weekly limit", key):
                    continue
                m["halt"] = f"weekly window at {100 * u['u7d']:.0f} % before {key}"; return False
            if (u.get("u5h") or 0) >= C.LIMIT_5H_WAIT or u.get("status") == "rejected":
                reset = u.get("reset_limited") if u.get("status") == "rejected" and u.get("reset_limited") else u.get("reset5h")
                if self.wait_until(m, reset, 60, C.MAX_WAIT_S, "5-hour limit", key):
                    continue
                m["halt"] = f"5-hour window at {u.get('u5h')} before {key}, reset unknown or too far"; return False
            if not self.exp.gpu_free(m, self):
                return False
            self.log(f"guard ok before {key}: u5h={u.get('u5h')} u7d={u['u7d']}")
            return True

    def run_config(self):
        C = self.cfg
        ver = subprocess.run([self.claude, "--version"], capture_output=True, text=True).stdout.strip()
        files = {os.path.basename(p): sha256(p) for p in self.exp.defining_files()}
        files["bash_denied.json"] = sha256(DENIAL_JSON)
        return dict(run_id=C.RUN_ID, claude_version=ver, claude_bin_sha256=sha256(self.claude), models=C.MODELS,
                    round_plan=C.ROUND_PLAN, cmd_template=session_cmd("<claude>", "<model>", C), instruction=INSTRUCTION,
                    files_sha256=files, data_sha256=self.exp.data_hashes(), settings=self.exp.settings(),
                    sandbox=SB.describe(self.exp.AGENT_GPU))

    def fix_run_config(self, m):
        rc = json.loads(json.dumps(self.run_config(), default=str))
        if not m.get("run_config"):
            m["run_config"] = dict(rc, fixed_at=now()); self.save(m); return None
        old = {k: v for k, v in m["run_config"].items() if k != "fixed_at"}
        diff = [k for k in rc if json.dumps(rc[k], sort_keys=True) != json.dumps(old.get(k), sort_keys=True)]
        return f"run configuration differs from the one fixed at {m['run_config']['fixed_at']}: {diff}" if diff else None

    def run_round(self, rnd):
        C = self.cfg
        m = self.load()
        if m.get("halt"):
            self.log(f"halted: {m['halt']} -- review, then clear with --clear-halt"); return
        err = self.fix_run_config(m)
        if err:
            m["halt"] = err; self.save(m); self.log("HALT: " + err); return
        model_short, sess, ids = C.ROUND_PLAN[rnd - 1]
        tasks = self.exp.tasks()
        entries = []
        for n in ids:
            key = f"{model_short}|{self.exp.KEY_PREFIX}{n}|s{sess}"
            m["entries"].setdefault(key, dict(key=key, round=rnd, model=C.MODELS[model_short], task=n, session=sess,
                                              status="pending", technical_restarts=0, attempts_log=[]))
            entries.append((m["entries"][key], tasks[n]))
        self.save(m)
        self.log(f"round {rnd} ({C.RUN_ID}): model {model_short}, tasks {ids}")
        for e, task in entries:
            if e["status"] in ("done", "failed_technical"):
                continue
            if e["status"] == "running":                  # the runner died during this session
                e["attempts_log"].append(dict(kind="runner_crash", started=e.get("started"), noted=now()))
                if e["technical_restarts"] >= C.TECHNICAL_RESTARTS:
                    e.update(status="failed_technical", outcome="runner_crash", finished=now()); self.save(m); continue
                e["technical_restarts"] += 1; e["status"] = "pending"; self.save(m)
            if self.spent(m) + session_cap(C, e["model"]) > C.COST_LIMIT_TOTAL:
                m["halt"] = f"total cost cap: spent ${self.spent(m):.2f}"; self.save(m); self.log("HALT: " + m["halt"]); return
            while True:
                if not self.guard(m, e["key"]):
                    e["status"] = "pending"; self.save(m); self.log("HALT: " + m["halt"]); return
                e["status"] = "running"; e["started"] = now(); self.save(m)
                try:
                    kind, meta = self.run_session(e["key"], e["model"], task)
                except TC.TermCheckError as ex:
                    e["status"] = "pending"; m["halt"] = f"term check before {e['key']}: {ex}"; self.save(m); self.log("HALT: " + m["halt"]); return
                e["cost"] = (e.get("cost") or 0) + (meta.get("cost") or 0)
                e["attempts_log"].append(dict(kind=kind, started=e["started"], finished=now(), dir=meta.get("dir"),
                                              exit_code=meta.get("exit_code"), cost=meta.get("cost")))
                if kind in TECHNICAL and e["technical_restarts"] < C.TECHNICAL_RESTARTS:
                    e["technical_restarts"] += 1; e["status"] = "pending"; self.save(m)
                    self.log(f"{e['key']}: technical abort ({kind}), restart {e['technical_restarts']}/{C.TECHNICAL_RESTARTS}")
                    if kind == "rate_limit":
                        lim = meta.get("limits") or {}
                        if not self.wait_until(m, lim.get("reset_limited") or lim.get("reset5h"), 60, C.MAX_WAIT_S, "5-hour limit", e["key"]):
                            time.sleep(1800)
                    continue
                e["status"] = "failed_technical" if kind in TECHNICAL else "done"
                break
            e.update(outcome=kind, finished=now(), model_init=meta.get("model_init"), models_used=meta.get("models_used"),
                     deltas_dir=meta.get("deltas_dir"),
                     dir=meta.get("dir"), limits=meta.get("limits"), usage=meta.get("usage"), wallclock_s=meta.get("wallclock_s"),
                     assistant_turns=meta.get("assistant_turns"), fwd_calls_ok=meta.get("fwd_calls_ok"),
                     final_source=meta.get("final_source"), token_budget=meta.get("token_budget"), thinking_text=meta["thinking_text"],
                     tokens=meta["tokens"]["best"], tokens_source=meta["tokens"]["source"])
            self.log(f"{e['key']}: {kind} turns={meta['assistant_turns']} fwd_ok={meta['fwd_calls_ok']} cost=${meta.get('cost')} t={meta['wallclock_s']}s")
            self.save(m)
        self.log(f"round {rnd} finished; spent ${self.spent(m):.2f}")


def main(exp, argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Run the agent sessions of one round (see the experiment's config.py).")
    ap.add_argument("--out", required=True, help="run directory (manifest, transcripts, final edits)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--round", type=int); g.add_argument("--status", action="store_true"); g.add_argument("--clear-halt", action="store_true")
    a = ap.parse_args(argv)
    r = Runner(exp, a.out)
    m = r.load()
    if a.status:
        print(json.dumps(dict(halt=m.get("halt"), spent=r.spent(m), entries={k: e["status"] for k, e in m["entries"].items()}), indent=1))
    elif a.clear_halt:
        m["events"].append(dict(t=now(), kind="halt_cleared", was=m.get("halt"))); m["halt"] = None; r.save(m)
    else:
        if not 1 <= a.round <= len(exp.cfg.ROUND_PLAN):
            raise SystemExit(f"round must be 1..{len(exp.cfg.ROUND_PLAN)}")
        r.run_round(a.round)
