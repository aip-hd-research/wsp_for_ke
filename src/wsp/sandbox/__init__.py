"""Landlock sandbox of an agent session (code condition): system dirs, claude binary, stripped Python, working dir, empty config dir.
Environment: WSP_CLAUDE_BIN, WSP_SANDBOX_PY, WSP_SANDBOX_PY_GPU (make_sandbox_python.sh), CLAUDE_CODE_OAUTH_TOKEN (never logged)."""
import glob, os, shutil, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
LANDLOCK = os.path.join(HERE, "landlock_exec.py")
SYS_PY = "/usr/bin/python3"
RO_SYSTEM = ["/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc", "/proc", "/sys", "/run/systemd/resolve"]
RW_DEV = ["/dev/null", "/dev/zero", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/pts", "/dev/shm", "/dev/ptmx"]
GPU_MEM_LIMIT = 14_000_000_000     # bytes for the agent's cupy pool; the ./fwd server shares the 24 GB card


def claude_bin():
    return os.path.realpath(os.environ.get("WSP_CLAUDE_BIN") or shutil.which("claude") or "claude")


def sandbox_py(gpu=False):
    v = os.environ.get("WSP_SANDBOX_PY_GPU" if gpu else "WSP_SANDBOX_PY")
    if not v:
        raise SystemExit("set WSP_SANDBOX_PY" + ("_GPU" if gpu else ""))
    return v


def oauth_token():
    return os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")


def gpu_device_files(index):
    """nvidia-smi index -> device files (the device minor need not equal the index, so map via the PCI bus id)."""
    bus = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"], capture_output=True,
                         text=True, check=True).stdout
    pci = {int(a): b.strip().lower() for a, b in (l.split(",") for l in bus.strip().splitlines())}[int(index)]
    info = open(f"/proc/driver/nvidia/gpus/{pci[4:] if pci.startswith('0000') and len(pci) > 12 else pci}/information").read()
    minor = int(info.split("Device Minor:")[1].split()[0])
    return [f"/dev/nvidia{minor}", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"]


def gpu_lib_path():
    sp = glob.glob(os.path.join(sandbox_py(True), "lib", "python3*", "site-packages"))[0]
    return ":".join(sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib"))))


def make_config_dir(path):
    os.makedirs(path, exist_ok=True); os.chmod(path, 0o700)
    return path


def wrap(cmd, work, config_dir, extra_ro=(), gpu=None):
    ro = RO_SYSTEM + [claude_bin(), sandbox_py()] + ([sandbox_py(True)] if gpu is not None else []) + list(extra_ro)
    rw = [work, config_dir] + RW_DEV + (gpu_device_files(gpu) if gpu is not None else [])
    args = [SYS_PY, "-I", LANDLOCK]
    for p in ro:
        args += ["--ro", p]
    for p in rw:
        args += ["--rw", p]
    return args + ["--"] + list(cmd)


def env_for(work, config_dir, threads=None):
    env = {k: os.environ[k] for k in ("USER", "LOGNAME", "LANG", "LC_ALL", "TERM") if k in os.environ}
    env.update(PATH="/usr/bin:/bin", HOME=work, TMPDIR=work, CLAUDE_CONFIG_DIR=config_dir, CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
               DISABLE_AUTOUPDATER="1", PIP_NO_INDEX="1", PYTHONDONTWRITEBYTECODE="1")
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    if oauth_token():
        env["CLAUDE_CODE_OAUTH_TOKEN"] = oauth_token()
    return env


def py_wrapper(work, gpu=None):
    """./py: the stripped interpreter with -s -E; with gpu one visible card, the CUDA libraries, the libnocomm preload and a local cupy cache."""
    p = os.path.join(work, "py")
    if gpu is None:
        open(p, "w").write(f'#!/bin/sh\nexec {sandbox_py()}/bin/python -s -E "$@"\n')
    else:
        g = sandbox_py(True)
        open(p, "w").write(f'#!/bin/sh\nexport CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH={gpu_lib_path()} LD_PRELOAD={g}/shim/libnocomm.so '
                           f'CUPY_GPU_MEMORY_LIMIT={GPU_MEM_LIMIT} CUPY_CACHE_DIR="$PWD/.cupy_cache"\nexec {g}/bin/python -s -E "$@"\n')
    os.chmod(p, 0o755)
    return p


def describe(gpu=None):
    return dict(mechanism="Landlock + seccomp (landlock_exec.py), inherited by all children", ro_system=RO_SYSTEM,
                claude_bin=claude_bin(), python=sandbox_py(gpu is not None), gpu=None if gpu is None else int(gpu),
                rw=["<workdir>", "<empty config dir>"] + RW_DEV, network="not restricted (needed for the API)")
