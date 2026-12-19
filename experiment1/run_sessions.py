"""Agent sessions of Experiment 1 (code condition): one session per item and model, see config.ROUND_PLAN.
    WSP_EXP1_DATA=<DATA_DIR> python experiment1/run_sessions.py --out <RUN_DIR> --round 1"""
import json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as C
from itemdata import load_items, frozen
from wsp import harness, sandbox as SB

PROMPT, ARCH = os.path.join(HERE, "prompts", "task_prompt.txt"), os.path.join(HERE, "prompts", "architecture.txt")
AGENT_FILES = [os.path.join(HERE, n) for n in ("fwd_client.py", "fwd_server.py", "edit_format.py")] + \
              [os.path.join(os.path.dirname(HERE), "src", "wsp", "oracle.py")]


class Exp1:
    cfg = C
    KEY_PREFIX, EDIT_FILE = "i", "edit.json"
    AGENT_GPU, AGENT_THREADS, EXTRA_RO = None, None, []

    def tasks(self):
        return load_items()

    def prepare(self, work, item):
        for n in ("model.safetensors", "tokenizer.json"):
            shutil.copyfile(os.path.join(C.BASE, n), os.path.join(work, n))
        shutil.copyfile(ARCH, os.path.join(work, "architecture.md"))
        SB.py_wrapper(work)
        open(os.path.join(work, "fwd"), "w").write(f"#!{SB.sandbox_py()}/bin/python -I\n" + open(os.path.join(HERE, "fwd_client.py")).read())
        os.chmod(os.path.join(work, "fwd"), 0o755)
        open(os.path.join(work, "task_prompt.md"), "w").write(open(PROMPT).read().format(
            prompt_json=json.dumps(item["prompt"]), top1_json=json.dumps(item["top1"]), target_json=json.dumps(item["target"]),
            budget=C.FWD_BUDGET, max_prompts=C.FWD_MAX_PROMPTS, max_tokens=C.FWD_MAX_TOKENS, max_turns=C.MAX_TURNS))

    def agent_texts(self):
        t = {"task_prompt template": open(PROMPT).read(), "architecture.md": open(ARCH).read()}
        t.update({os.path.basename(p): open(p).read() for p in AGENT_FILES})
        return t

    def session_meta(self, key, item):
        return dict(item=item["n"])

    def oracle(self, work, fwd_log, key, item):
        argv = [sys.executable, os.path.join(HERE, "fwd_server.py"), "--sock", os.path.join(work, ".fwd.sock"), "--log", fwd_log,
                "--weights", os.path.join(C.BASE, "model.safetensors"), "--tokenizer", os.path.join(C.BASE, "tokenizer.json"),
                "--target-id", str(item["target_id"]), "--budget", str(C.FWD_BUDGET), "--max-prompts", str(C.FWD_MAX_PROMPTS),
                "--max-tokens", str(C.FWD_MAX_TOKENS), "--max-entries", str(C.MAX_EDIT_ENTRIES or 0)]
        return argv, {"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8"}

    @staticmethod
    def edit_valid(path):
        try:
            json.load(open(path)); return True
        except (OSError, ValueError):
            return False

    def collect(self, work, part, key, item, meta):
        """Final edit.json; if it does not parse (session ended during a write), the last valid snapshot."""
        for n in ("edit.json", "notes.md"):
            if os.path.exists(os.path.join(work, n)):
                shutil.copyfile(os.path.join(work, n), os.path.join(part, n))
        meta["final_source"] = None
        f = os.path.join(part, "edit.json")
        if os.path.exists(f):
            if self.edit_valid(f):
                meta["final_source"] = "edit.json"
            else:
                os.replace(f, os.path.join(part, "edit_final_invalid.json"))
                if os.path.exists(os.path.join(part, "edit_last_valid.json")):
                    shutil.copyfile(os.path.join(part, "edit_last_valid.json"), f); meta["final_source"] = "snapshot"

    def after_session(self, part, meta):
        pass

    def gpu_free(self, m, runner):
        return True

    def defining_files(self):
        return [PROMPT, ARCH, os.path.join(HERE, "config.py"), harness.__file__] + AGENT_FILES

    def data_hashes(self):
        return {k: harness.sha256(frozen(f, k)) for f, k in ((C.ITEMS_FILE, "items"), (C.PROBES_FILE, "probes"), (C.NEIGH_FILE, "neighbourhood"))}

    def settings(self):
        keys = ("MAX_TURNS", "OUTPUT_TOKEN_BUDGET", "SESSION_TIMEOUT", "COST_LIMIT_SESSION", "COST_LIMIT_TOTAL", "LIMIT_7D_PAUSE",
                "LIMIT_5H_WAIT", "TECHNICAL_RESTARTS", "FWD_BUDGET", "FWD_MAX_PROMPTS", "FWD_MAX_TOKENS", "MAX_EDIT_ENTRIES",
                "EFFORT", "THINKING_DISPLAY")
        return {k: getattr(C, k) for k in keys}


if __name__ == "__main__":
    harness.main(Exp1())
