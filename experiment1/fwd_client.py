"""./fwd --edit <draft.json | none> --prompts <file>
Runs the model (original weights + your draft edit, applied in memory) on your prompts and prints, per prompt,
the top-5 next tokens with probabilities and the log-prob of the desired target token.
Prompt file: one prompt per line (trailing spaces are kept; empty lines ignored), or a .json file with a list of strings
(use JSON if a prompt contains a newline). Failed calls do not use budget."""
import json, os, socket, sys

def main(argv):
    if "-h" in argv or "--help" in argv or "--edit" not in argv or "--prompts" not in argv:
        print(__doc__); return 2
    e = argv[argv.index("--edit") + 1]; p = argv[argv.index("--prompts") + 1]
    try:
        if p.endswith(".json"):
            prompts = json.load(open(p))
        else:
            prompts = [l.rstrip("\n") for l in open(p) if l.strip()]
        edit = None if e == "none" else json.load(open(e))
    except Exception as ex:
        print(f"ERROR: could not read input ({type(ex).__name__}: {ex}). Budget not used."); return 1
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fwd.sock"))
    s.sendall((json.dumps(dict(edit=edit, edit_name=os.path.basename(e), prompts=prompts)) + "\n").encode())
    buf = b""
    while not buf.endswith(b"\n"):
        c = s.recv(1 << 20)
        if not c:
            break
        buf += c
    r = json.loads(buf.decode()); print(r["text"]); return 0 if r["ok"] else 1

sys.exit(main(sys.argv[1:]))
