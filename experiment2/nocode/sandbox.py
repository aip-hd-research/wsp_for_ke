"""Sandbox without own code: CLI permissions, PreToolUse hook (server.bash_grammar) and Landlock (writable dirs not executable,
interpreters, compilers, editors and debuggers not readable); the clients and the hook are bash scripts talking to the server over TCP."""
import os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
from wsp.sandbox import LANDLOCK, SYS_PY, claude_bin

COMMANDS = ("fwd", "act", "weight", "unembed", "show", "lens", "dot")
EXCLUDE = re.compile(r"^(python.*|pydoc.*|perl.*|cpan.*|ruby.*|irb.*|gem.*|node.*|npm|npx|php.*|lua.*|tclsh.*|wish.*|expect|"
                     r"gawk.*|mawk|nawk|awk|busybox|gcc.*|g\+\+.*|cc|c\+\+|cpp.*|clang.*|x86_64-linux-gnu-.*|as|ld|ld\..*|gold|"
                     r"make.*|cmake|vim.*|vi|view|ex|rvim|rview|nvim|ed|red|sed|jq|gdb.*|strace.*|ltrace|sqlite3|R|Rscript|julia|"
                     r"guile.*|java.*|bun|deno|uv|uvx|pixi|conda|pip.*|docker.*|podman|unshare|nsenter|chroot|sudo.*|su|pkexec|"
                     r"screen.*|tmux|script|scriptlive|scriptreplay|ssh.*|scp|sftp|curl|wget|nc|netcat|socat|bpftrace|.*-bpfcc|"
                     r"gdbus|dbus-.*|systemd-run|run-parts|crontab|at|batch)$")
SYSTEM_DIRS = ["/etc", "/proc", "/sys", "/run/systemd/resolve"]
DEV_RW = ["/dev/null", "/dev/zero", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/pts", "/dev/ptmx"]


def _ino(p):
    try:
        st = os.stat(p); return (st.st_dev, st.st_ino)
    except OSError:
        return None


def system_ro():
    """Read-only (+exec) rules: /usr as directories, bin and sbin file by file without the excluded programs."""
    out, excluded = [], []
    files = [os.path.join(d, f) for d in ("/usr/bin", "/usr/sbin") for f in sorted(os.listdir(d))
             if not os.path.isdir(os.path.join(d, f))]
    bad = {_ino(p) for p in files if EXCLUDE.match(os.path.basename(p)) or EXCLUDE.match(os.path.basename(os.path.realpath(p)))} - {None}
    for p in files:
        (excluded if (EXCLUDE.match(os.path.basename(p)) or _ino(p) in bad) else out).append(p)
    for d in sorted(os.listdir("/usr")):
        p = os.path.join("/usr", d)
        if d in ("bin", "sbin"):
            continue
        elif d == "local":
            out += [os.path.join(p, x) for x in sorted(os.listdir(p)) if x != "bin"]
        elif os.path.isdir(p) and not os.path.islink(p):
            out.append(p)
    return out + SYSTEM_DIRS, excluded


def write_clients(bindir, port, secret):
    """Bash clients (one per command) and the PreToolUse hook script, read-only."""
    os.makedirs(bindir, exist_ok=True)
    for c in COMMANDS:
        open(os.path.join(bindir, c), "w").write(
            "#!/bin/bash\n"
            f"exec 3<>/dev/tcp/127.0.0.1/{port} 2>/dev/null || {{ echo 'ERROR: the tool server is not reachable.'; exit 1; }}\n"
            f"{{ echo '{secret}'; echo '{c}'; for a in \"$@\"; do printf '%s' \"$a\" | base64 -w0; echo; done; echo .; }} >&3\n"
            "while IFS= read -r line <&3 || [ -n \"$line\" ]; do printf '%s\\n' \"$line\"; done\n")
    open(os.path.join(bindir, "pretool"), "w").write(
        "#!/bin/bash\n"
        "p=$(cat)\n"
        f"exec 3<>/dev/tcp/127.0.0.1/{port} 2>/dev/null || {{ echo 'tool server not reachable' >&2; exit 2; }}\n"
        f"{{ echo '{secret}'; echo '__hook__'; printf '%s' \"$p\" | base64 -w0; echo; echo .; }} >&3\n"
        "while IFS= read -r line <&3 || [ -n \"$line\" ]; do printf '%s\\n' \"$line\"; done\n")
    for f in os.listdir(bindir):
        os.chmod(os.path.join(bindir, f), 0o555)
    os.chmod(bindir, 0o555)


def link_commands(work, bindir):
    for c in COMMANDS:
        os.symlink(os.path.join(bindir, c), os.path.join(work, c))


def wrap(cmd, work, cfg, tmp, bindir, extra_ro=()):
    ro, _ = system_ro()
    ro += [claude_bin(), bindir] + list(extra_ro)
    args = [SYS_PY, "-I", LANDLOCK]
    for p in ro:
        args += ["--ro", p]
    for p in [work, cfg, tmp] + DEV_RW:
        args += ["--rwn", p]
    return args + ["--"] + list(cmd)


def env_for(work, cfg, tmp, token):
    env = {k: os.environ[k] for k in ("USER", "LOGNAME", "LANG", "LC_ALL", "TERM") if k in os.environ}
    env.update(PATH="/usr/bin:/bin", HOME=tmp, TMPDIR=tmp, CLAUDE_CONFIG_DIR=cfg, CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
               DISABLE_AUTOUPDATER="1", SHELL="/bin/bash")
    if token:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = token
    return env


def describe():
    ro, excluded = system_ro()
    return dict(mechanism="Landlock (writable dirs without exec) + seccomp; CLI allowlist; PreToolUse grammar hook",
                claude_bin=claude_bin(), writable_noexec=["<workdir>", "<config dir>", "<tmp/home>"] + DEV_RW,
                not_accessible_examples=sorted(excluded)[:40], n_excluded=len(excluded), python_inside=False)
