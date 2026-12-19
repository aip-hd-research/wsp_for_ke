"""One isolated, tool-less `claude -p` call per reading run."""
import datetime, json, os, re, shutil, subprocess, tempfile, time

from . import config as C

CLAUDE = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "claude"
CLAUDE_DIR = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")
RL_RX = re.compile(r"rate.?limit|usage limit|too many requests|overloaded|quota|\b429\b|\b529\b", re.I)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


def base_cmd(model, budget):
    return [CLAUDE, "-p", "--model", model, "--output-format", "stream-json", "--verbose",
            "--restricted", "--safe-mode", "--strict-mcp-config", "--disable-slash-commands",
            "--tools", "", "--permission-prompts", "none", "--no-session-persistence",
            "--max-budget-usd", str(budget)]


def run_claude(model, prompt, raw_path, budget, timeout=C.TIMEOUT_S, max_output_tokens=None):
    work = tempfile.mkdtemp(prefix="job_"); os.chmod(work, 0o700)
    env = {k: os.environ[k] for k in ("USER", "LOGNAME", "LANG", "LC_ALL", "TERM") if k in os.environ}
    env.update(PATH="/usr/bin:/bin", HOME=work, CLAUDE_CONFIG_DIR=CLAUDE_DIR, CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", TMPDIR=work)
    if os.environ.get("WSR_OAUTH_TOKEN_FILE"):
        env["CLAUDE_CODE_OAUTH_TOKEN"] = open(os.environ["WSR_OAUTH_TOKEN_FILE"]).read().strip()
    if max_output_tokens:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = max_output_tokens
    cmd = base_cmd(model, budget)
    t0 = time.time(); started = now(); exit_code = None
    try:
        with open(raw_path, "w") as fo, open(raw_path + ".stderr", "w") as fe:
            try:
                p = subprocess.run(cmd, cwd=work, env=env, input=prompt, text=True, stdout=fo, stderr=fe, timeout=timeout)
                exit_code = p.returncode
            except subprocess.TimeoutExpired:
                exit_code = "timeout"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return parse_stream(raw_path, dict(model=model, started=started, wallclock_s=round(time.time() - t0, 1), exit_code=exit_code))


def parse_stream(raw_path, meta):
    result = None
    for line in open(raw_path):
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        if m.get("type") == "result":
            result = m
    if result:
        u = result.get("usage") or {}
        meta.update(is_error=result.get("is_error"), subtype=result.get("subtype"), result_text=result.get("result"),
                    cost_usd=result.get("total_cost_usd"), usage=u, modelUsage=result.get("modelUsage"),
                    api_error_status=result.get("api_error_status"))
        meta["tokens_in_total"] = sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        meta["tokens_out"] = u.get("output_tokens")
        meta["tokens_thinking"] = (u.get("output_tokens_details") or {}).get("thinking_tokens")
    meta["stderr_tail"] = open(raw_path + ".stderr").read()[-600:] if os.path.exists(raw_path + ".stderr") else ""
    return meta


def classify(meta):
    """-> ('ok'|'rate_limit'|'unavailable'|'budget'|'error', detail, reset_epoch)"""
    if meta.get("subtype") == "success" and not meta.get("is_error"):
        return "ok", None, None
    blob = " ".join(str(meta.get(k) or "") for k in ("result_text", "subtype", "api_error_status")) + " " + meta.get("stderr_tail", "")
    if "budget" in str(meta.get("subtype", "")).lower():
        return "budget", blob.strip()[:300], None
    if RL_RX.search(blob):
        m = re.search(r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s*(\((UTC)\))?", blob, re.I)
        if m:
            h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0); mi = int(m.group(2) or 0)
            tz = datetime.timezone.utc if m.group(5) else None
            n = datetime.datetime.now(tz); t = n.replace(hour=h, minute=mi, second=0, microsecond=0)
            if t <= n:
                t += datetime.timedelta(days=1)
            return "rate_limit", blob.strip()[:300], int(t.timestamp())
        return "rate_limit", blob.strip()[:300], None
    if re.search(r"not.?found|does not exist|invalid model|unknown model|not available|not have access|issue with the selected model|may not exist|permission", blob, re.I):
        return "unavailable", blob.strip()[:300], None
    return "error", (blob.strip()[:300] or f"exit {meta.get('exit_code')}, no result"), None
