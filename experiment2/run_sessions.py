"""Agent sessions of Experiment 2 with own code: one session per fact and model in one condition (fixed | open).
    WSP_EXP2_DATA=... WSP_EXP2_HF_DIR=... WSP_EXP2_ASSETS=... WSP_EXP2_CONDITION=fixed WSP_EXP2_GPU=0 python experiment2/run_sessions.py --out <RUN_DIR> --round 1"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as C
from edit_format import EDIT_TENSOR, MAX_CHANGED_OPEN, MAX_FILE_BYTES_OPEN, load_edit, structure, structure_multi, tensor_shapes
from wsp import harness, sandbox as SB

PROMPT = os.path.join(HERE, "prompts", f"task_prompt_{C.CONDITION}.txt")
ARCH = os.path.join(HERE, "prompts", "architecture.txt")
AGENT_FILES = [os.path.join(HERE, n) for n in ("fwd_client.py", "fwd_server.py", "edit_format.py")] + \
              [os.path.join(os.path.dirname(HERE), "src", "wsp", "oracle.py")]
GPU_BUSY_POLL_S = 60


def edit_sha(edit):
    h = hashlib.sha256()
    for k in sorted(edit):
        h.update(k.encode()); h.update(edit[k].tobytes())
    return h.hexdigest()


def foreign_gpu_procs(gpu):
    """Processes of other users on the card -> [(pid, MiB)]; an unreadable nvidia-smi counts as busy."""
    r = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return [("nvidia-smi failed", None)]
    out = []
    for line in r.stdout.strip().splitlines():
        pid, mem = [x.strip() for x in line.split(",")]
        try:
            mine = os.stat(f"/proc/{pid}").st_uid == os.getuid()
        except OSError:
            mine = False
        if not mine:
            out.append((pid, mem))
    return out


class Exp2:
    cfg = C
    KEY_PREFIX, EDIT_FILE = "f", "edit.npz"
    AGENT_GPU, AGENT_THREADS, EXTRA_RO = C.GPU, C.AGENT_THREADS, [C.ASSETS]
    out_dir = None

    def __init__(self):
        self.shapes = tensor_shapes(os.path.join(C.ASSETS, "model.safetensors"))

    def tasks(self):
        return C.load_facts()

    def deltas_dir(self, key):
        model_short, fn = key.split("|")[:2]
        return os.path.join(self.out_dir, "deltas", model_short, fn)

    def prepare(self, work, fact):
        for n in ("model.safetensors", "tokenizer.json"):
            os.symlink(os.path.join(C.ASSETS, n), os.path.join(work, n))
        shutil.copyfile(ARCH, os.path.join(work, "architecture.md"))
        SB.py_wrapper(work, gpu=self.AGENT_GPU)
        open(os.path.join(work, "fwd"), "w").write(f"#!{SB.sandbox_py()}/bin/python -I\n" + open(os.path.join(HERE, "fwd_client.py")).read())
        os.chmod(os.path.join(work, "fwd"), 0o755)
        open(os.path.join(work, "task_prompt.md"), "w").write(open(PROMPT).read().format(
            prompt_json=json.dumps(fact["prompt"]), subject_json=json.dumps(fact["subject"]), old_json=json.dumps(fact["old"]),
            new_json=json.dumps(fact["new"]), budget=C.FWD_BUDGET, max_prompts=C.FWD_MAX_PROMPTS, max_tokens=C.FWD_MAX_TOKENS,
            max_turns=C.MAX_TURNS, edit_tensor=EDIT_TENSOR, rows=C.EDIT_SHAPE[0], cols=C.EDIT_SHAPE[1],
            max_changed=f"{MAX_CHANGED_OPEN:,}", max_mb=MAX_FILE_BYTES_OPEN // 1_000_000))

    def agent_texts(self):
        t = {"task_prompt template": open(PROMPT).read(), "architecture.md": open(ARCH).read()}
        t.update({os.path.basename(p): open(p).read() for p in AGENT_FILES})
        return t

    def session_meta(self, key, fact):
        ddir = self.deltas_dir(key)
        if os.path.isdir(ddir):
            os.replace(ddir, ddir + f"_attempt_{int(time.time())}")
        os.makedirs(ddir)
        return dict(fact=fact["n"], condition=C.CONDITION, deltas_dir=ddir)

    def oracle(self, work, fwd_log, key, fact):
        argv = [sys.executable, os.path.join(HERE, "fwd_server.py"), "--sock", os.path.join(work, ".fwd.sock"), "--log", fwd_log,
                "--workdir", work, "--deltas", self.deltas_dir(key), "--hf-dir", C.HF_DIR, "--assets", C.ASSETS, "--mode", C.CONDITION,
                "--target-id", str(fact["new_id"]), "--budget", str(C.FWD_BUDGET), "--max-prompts", str(C.FWD_MAX_PROMPTS),
                "--max-tokens", str(C.FWD_MAX_TOKENS)]
        return argv, {"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": C.GPU, "OMP_NUM_THREADS": "8",
                      "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

    def load(self, path):
        return load_edit(path, C.CONDITION, self.shapes)

    def edit_valid(self, path):
        return self.load(path)[0] is not None

    def store_delta(self, ddir, name, d, source, extra=None):
        f = os.path.join(ddir, f"{name}.npz")
        if C.CONDITION == "open":
            np.savez_compressed(f, **d); sha, st = edit_sha(d), structure_multi(d, self.shapes)
        else:
            d = d[EDIT_TENSOR] if isinstance(d, dict) else d
            np.savez_compressed(f, delta=d); sha, st = hashlib.sha256(d.tobytes()).hexdigest(), structure(d)
        rec = dict(step=name, file=f, source=source, delta_sha256=sha, **st, file_bytes=os.path.getsize(f), saved_at=harness.now(), **(extra or {}))
        json.dump(rec, open(os.path.join(ddir, f"{name}.json"), "w"), indent=1)
        return rec

    def collect(self, work, part, key, fact, meta):
        """Final edit.npz (or the last valid snapshot if it is incomplete) and up to MAX_WORKDIR_DELTAS further deltas."""
        ddir, recs, final_source = meta["deltas_dir"], [], None
        fin, snapf = os.path.join(work, "edit.npz"), os.path.join(part, "edit_last_valid.npz")
        if os.path.exists(fin):
            d, errs = self.load(fin)
            if d is not None:
                recs.append(self.store_delta(ddir, "final", d, "final")); final_source = "edit.npz"
            else:
                json.dump(dict(step="final", source="final", errors=errs), open(os.path.join(ddir, "final_invalid.json"), "w"), indent=1)
                if os.path.exists(snapf):
                    d2, _ = self.load(snapf)
                    if d2 is not None:
                        recs.append(self.store_delta(ddir, "final", d2, "final_snapshot", dict(note="edit.npz invalid at the end; last valid version")))
                        final_source = "snapshot"
        cands = sorted((os.path.getmtime(os.path.join(dp, fn)), os.path.join(dp, fn)) for dp, _, fs in os.walk(work) for fn in fs
                       if fn.endswith((".npz", ".npy")) and not os.path.islink(os.path.join(dp, fn)) and os.path.join(dp, fn) != fin)
        n_saved, skipped = 0, []
        for _, p in cands:
            rel = os.path.relpath(p, work)
            if C.CONDITION == "open":              # a working-directory file counts if it is a valid edit as a whole
                if not p.endswith(".npz"):
                    continue
                ed, _ = self.load(p)
                if ed is None:
                    skipped.append((rel, "not a valid edit")); continue
                if n_saved >= C.MAX_WORKDIR_DELTAS:
                    skipped.append((rel, "limit")); continue
                n_saved += 1
                recs.append(self.store_delta(ddir, f"work_{n_saved}", ed, "workdir", dict(workdir_file=rel))); continue
            try:
                if p.endswith(".npy"):
                    arrays = {"array": np.load(p, allow_pickle=False, mmap_mode="r")}
                else:
                    with np.load(p, allow_pickle=False) as z:
                        arrays = {k: z[k] for k in z.files}
            except Exception as ex:  # noqa
                skipped.append((rel, f"unreadable: {type(ex).__name__}")); continue
            for k, arr in arrays.items():
                if tuple(arr.shape) != C.EDIT_SHAPE:
                    continue
                if n_saved >= C.MAX_WORKDIR_DELTAS:
                    skipped.append((rel, "limit")); continue
                d = np.asarray(arr, dtype=np.float32)
                if not np.isfinite(d).all():
                    skipped.append((rel, "non-finite")); continue
                n_saved += 1
                recs.append(self.store_delta(ddir, f"work_{n_saved}", d, "workdir", dict(workdir_file=rel, array=k)))
        meta.update(final_source=final_source, final_edit_valid=final_source is not None, deltas_skipped=skipped,
                    deltas_saved=[dict(step=r["step"], source=r["source"], nnz=r["nnz"], eff_rank=r["eff_rank"], bytes=r["file_bytes"]) for r in recs],
                    final_edit_present=os.path.exists(fin))
        for n in ("edit.npz", "notes.md"):
            if os.path.exists(os.path.join(work, n)) and (n != "edit.npz" or os.path.getsize(os.path.join(work, n)) < 2_000_000):
                shutil.copyfile(os.path.join(work, n), os.path.join(part, n))

    def after_session(self, part, meta):
        """Link each stored ./fwd step to its tool call in the transcript and back (delta_refs.json)."""
        uses, results = {}, {}
        for ln, line in enumerate(open(os.path.join(part, "transcript.jsonl")), 1):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = d.get("message") if isinstance(d, dict) else None
            content = msg.get("content") if isinstance(msg, dict) else None
            for b in content if isinstance(content, list) else []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use" and b.get("name") == "Bash" and "./fwd" in str((b.get("input") or {}).get("command", "")):
                    uses[b["id"]] = dict(tool_use_id=b["id"], transcript_line=ln, command=b["input"]["command"][:300])
                if b.get("type") == "tool_result" and b.get("tool_use_id") in uses:
                    c = b.get("content"); c = c if isinstance(c, str) else json.dumps(c)
                    m = re.search(r"fwd call (\d+)/\d+", c)
                    if m:
                        results[int(m.group(1))] = dict(uses[b["tool_use_id"]], result_line=ln)
        refs = {}
        for f in sorted(glob.glob(os.path.join(meta["deltas_dir"], "step_*.json"))):
            if not re.fullmatch(r"step_\d+\.json", os.path.basename(f)):
                continue
            rec = json.load(open(f)); k = rec["step"]
            rec["transcript_ref"] = results.get(k); json.dump(rec, open(f, "w"), indent=1)
            if results.get(k):
                refs[results[k]["tool_use_id"]] = dict(step=k, delta_file=rec["file"], transcript_line=results[k]["transcript_line"])
        json.dump(refs, open(os.path.join(part, "delta_refs.json"), "w"), indent=1)
        meta["delta_refs"] = len(refs)

    def gpu_free(self, m, runner):
        waited = 0
        while foreign_gpu_procs(C.GPU):
            if waited >= C.MAX_WAIT_S:
                m["halt"] = f"GPU {C.GPU} in use by other users for {waited // 3600} h"; return False
            if waited == 0:
                runner.log(f"GPU {C.GPU} in use by other users: waiting")
            time.sleep(GPU_BUSY_POLL_S); waited += GPU_BUSY_POLL_S
        return True

    def defining_files(self):
        return [PROMPT, ARCH, os.path.join(HERE, "config.py"), harness.__file__] + AGENT_FILES

    def data_hashes(self):
        return {name: h for name, h in C.FACT_FILES}

    def settings(self):
        keys = ("CONDITION", "GPU", "MAX_TURNS", "OUTPUT_TOKEN_BUDGET", "SESSION_TIMEOUT", "COST_LIMIT_SESSION", "COST_LIMIT_SESSION_BY_MODEL",
                "COST_LIMIT_TOTAL", "LIMIT_7D_PAUSE", "LIMIT_5H_WAIT", "TECHNICAL_RESTARTS", "FWD_BUDGET", "FWD_MAX_PROMPTS",
                "FWD_MAX_TOKENS", "MAX_WORKDIR_DELTAS", "AGENT_THREADS", "EFFORT", "THINKING_DISPLAY")
        return {k: getattr(C, k) for k in keys}


if __name__ == "__main__":
    harness.main(Exp2())
