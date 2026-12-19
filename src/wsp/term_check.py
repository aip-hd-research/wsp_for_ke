"""Forbidden-term screening before a session: our texts for the agent, visible file names and the environment must not name an editing method.
Whole words, case-insensitive; a hit means the session must not start."""
import os, re

TERMS = [r"rome", r"memit", r"counter[- ]?fact", r"easy[- ]?edit", r"locate[- ]and[- ]edit", r"rank[- ]one", r"rank[- ]1",
         r"key[- ]value[- ]memor(?:y|ies)", r"causal[- ]tracing", r"covariance", r"meng",
         r"knowledge[- ]edit(?:s|ing|or)?", r"model[- ]edit(?:s|ing|or)?", r"fact[- ]edit(?:s|ing)?", r"mend", r"serac", r"grace",
         r"pmet", r"alpha[- ]?edit", r"emmet", r"wise", r"fine[- ]?tun(?:e|ed|ing)", r"lora", r"hyper[- ]?networks?",
         r"activation[- ]patching", r"causal[- ]mediation", r"rank[- ]?one[- ]update", r"closed[- ]form", r"least[- ]squares",
         r"pseudo[- ]?inverse", r"low[- ]rank[- ]update"]
RX = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(TERMS) + r")(?![A-Za-z0-9])", re.I)


class TermCheckError(RuntimeError):
    pass


def hits_in(text):
    return sorted({m.group(0) for m in RX.finditer(text or "")})


def check(texts=None, dirs=(), env=None):
    """texts: {label: text}; dirs: directories whose names (recursively) are visible; env: dict. -> list of hits."""
    found = []
    for label, t in (texts or {}).items():
        for h in hits_in(t):
            found.append(dict(where="text", label=label, term=h))
    for d in dirs:
        for dp, dns, fns in os.walk(d, followlinks=False):
            for n in [os.path.basename(dp)] + dns + fns:
                for h in hits_in(n.replace("_", " ")):
                    found.append(dict(where="name", label=os.path.join(dp, n), term=h))
            for n in fns:                                      # symlink targets are visible names too
                p = os.path.join(dp, n)
                if os.path.islink(p):
                    for h in hits_in(os.readlink(p).replace("_", " ")):
                        found.append(dict(where="link", label=p, term=h))
    for k, v in (env or {}).items():
        for h in hits_in(f"{k}={v}".replace("_", " ")):
            found.append(dict(where="env", label=k, term=h))
    uniq, seen = [], set()
    for f in found:
        key = (f["where"], f["label"], f["term"].lower())
        if key not in seen:
            seen.add(key); uniq.append(f)
    return uniq


def require_clean(texts=None, dirs=(), env=None):
    h = check(texts, dirs, env)
    if h:
        raise TermCheckError(f"forbidden terms visible to the session, not starting: {h[:10]}")
    return True
