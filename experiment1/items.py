"""Item selection of Experiment 1 from the Pile validation split; stages split, count, cands, check, freeze.
    WSP_EXP1_DATA=<DATA_DIR> python experiment1/items.py <stage> --val <PILE_VAL>/val.jsonl [--v1-items F --v1-neighbourhood F]"""
import argparse, hashlib, json, os, re, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

SRC = None
SRC_REPO, SRC_REVISION = "EleutherAI/pile_val_test", "05b327037e6301f256d8df32193756edc4c8e3bd"
SRC_SHA256 = "dbbc4c90f3390e429047a10f02c85516027cf46a95f40aeecff4acf2bc721450"
WORK = C.WORK
TOKENIZER = os.path.join(C.BASE, "tokenizer.json")
V1_ITEMS = V1_NEIGH = None
SEED = 20261128
N_B, N_C = 20000, 5000              # documents in parts (b) and (c); part (a) = all others
MIN_FREQ = 20
EXCLUDED_SUBSETS_A = {"Github", "DM Mathematics"}   # part (a) only
NMIN, NMAX = 4, 10

sha = lambda b: hashlib.sha256(b).hexdigest()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stage_split():
    h = hashlib.sha256()
    with open(SRC, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    assert h.hexdigest() == SRC_SHA256, "val.jsonl hash changed"
    from datasets import load_dataset
    p10k = load_dataset("NeelNanda/pile-10k", split="train")
    used = {sha(t.encode()) for t in p10k["text"]}
    texts, metas = [], []
    for line in open(SRC):
        d = json.loads(line); texts.append(d["text"]); metas.append((d.get("meta") or {}).get("pile_set_name"))
    hs = [sha(t.encode()) for t in texts]
    excl = [i for i, x in enumerate(hs) if x in used or not texts[i].strip()]
    # identical texts go to the part of their first occurrence
    keep, seen, excl_set = [], set(), set(excl)
    dup = 0
    for i, x in enumerate(hs):
        if i in excl_set:
            continue
        if x in seen:
            dup += 1; continue
        seen.add(x); keep.append(i)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(keep))
    keep = np.array(keep)[perm]
    parts = dict(b=sorted(keep[:N_B].tolist()), c=sorted(keep[N_B:N_B + N_C].tolist()), a=sorted(keep[N_B + N_C:].tolist()))
    assert not (set(parts["a"]) & set(parts["b"])) and not (set(parts["a"]) & set(parts["c"])) and not (set(parts["b"]) & set(parts["c"]))
    os.makedirs(WORK, exist_ok=True)
    rep = dict(source=dict(repo=SRC_REPO, file="val.jsonl", revision=SRC_REVISION, sha256=SRC_SHA256, n_docs=len(texts)),
               excluded_in_pile10k=sum(1 for i in excl if hs[i] in used), excluded_empty=sum(1 for i in excl if hs[i] not in used),
               duplicates_inside_val_dropped=dup, seed=SEED,
               parts={k: dict(n_docs=len(v), sha256_of_index_list=sha(json.dumps(v).encode()),
                              chars=int(sum(len(texts[i]) for i in v))) for k, v in parts.items()},
               subsets={k: dict(sorted(__import__("collections").Counter(metas[i] for i in v).most_common(8))) for k, v in parts.items()})
    json.dump(parts, open(os.path.join(WORK, "parts.json"), "w"))
    json.dump(rep, open(os.path.join(WORK, "split_report.json"), "w"), indent=1)
    log(json.dumps({k: v for k, v in rep.items() if k != "subsets"}, indent=1))


def load_texts(idx):
    want = set(idx); out = {}
    for i, line in enumerate(open(SRC)):
        if i in want:
            out[i] = json.loads(line)["text"]
    return [out[i] for i in idx]


P64 = np.uint64(1000003)


def stage_count():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    parts = json.load(open(os.path.join(WORK, "parts.json")))
    subset = {}
    want = set(parts["a"])
    for i, line in enumerate(open(SRC)):
        if i in want:
            subset[i] = (json.loads(line).get("meta") or {}).get("pile_set_name")
    used = [i for i in parts["a"] if subset[i] not in EXCLUDED_SUBSETS_A]
    json.dump(dict(excluded_subsets=sorted(EXCLUDED_SUBSETS_A), n_part_a=len(parts["a"]), n_used=len(used),
                   excluded={k: sum(1 for i in parts["a"] if subset[i] == k) for k in sorted(EXCLUDED_SUBSETS_A)}, used=used),
              open(os.path.join(WORK, "a_used.json"), "w"))
    texts = load_texts(used); log("part a docs used", len(texts), "of", len(parts["a"]))
    ids = []
    for s in range(0, len(texts), 20000):
        ids += [e.ids for e in tok.encode_batch(texts[s:s + 20000])]
    lens = np.array([len(x) for x in ids]); log("tokens", int(lens.sum()))
    T = np.full(int(lens.sum()) + len(ids), -1, dtype=np.int64)            # -1 separates documents
    pos = 0
    for x in ids:
        T[pos:pos + len(x)] = x; pos += len(x) + 1
    np.save(os.path.join(WORK, "a_tokens.npy"), T.astype(np.int32))
    sep = np.concatenate([[0], np.cumsum(T == -1)])
    Tu = (T + 1).astype(np.uint64)
    h = np.zeros(len(T), dtype=np.uint64)
    rep = {}
    with np.errstate(over="ignore"):
        for n in range(1, NMAX + 1):
            h = h[:len(T) - n + 1] * P64 + Tu[n - 1:]
            if n < NMIN:
                continue
            valid = (sep[n:len(T) + 1] - sep[0:len(T) - n + 1]) == 0
            starts = np.nonzero(valid)[0]
            hv = h[starts]
            u, first, cnt = np.unique(hv, return_index=True, return_counts=True)
            k = cnt >= MIN_FREQ
            np.savez(os.path.join(WORK, f"ngram_{n}.npz"), hash=u[k], count=cnt[k], first=starts[first[k]])
            rep[n] = dict(windows=int(len(hv)), distinct=int(len(u)), frequent=int(k.sum()))
            log("n", n, rep[n])
    json.dump(dict(tokens=int(lens.sum()), docs=len(ids), ngrams=rep, min_freq=MIN_FREQ), open(os.path.join(WORK, "count_report.json"), "w"), indent=1)


STOP = None
SEQ = [["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"],
       ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"],
       ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
       ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"],
       ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"],
       [str(k) for k in range(0, 101)],
       list("abcdefghijklmnopqrstuvwxyz"),
       ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"],
       ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"],
       ["spring", "summer", "autumn", "winter"], ["north", "east", "south", "west"],
       ["red", "orange", "yellow", "green", "blue", "indigo", "violet"],
       ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"],
       ["do", "re", "mi", "fa", "sol", "la", "ti"], ["morning", "afternoon", "evening", "night"]]
SEQ_WORDS = {w for g in SEQ for w in g}
TITLES = {"president", "senator", "governor", "mr", "mrs", "ms", "dr", "prof", "professor", "judge", "justice",
          "king", "queen", "prince", "princess", "pope", "saint", "secretary", "minister", "chancellor",
          "mayor", "representative", "sir", "lord", "lady", "captain", "reverend", "bishop", "cardinal",
          "chairman", "commissioner", "lieutenant", "colonel", "sergeant", "emperor", "empress", "sheikh", "ayatollah",
          "rabbi", "pastor", "detective", "admiral", "ambassador"}
PLACE = {"street", "st", "avenue", "ave", "road", "rd", "floor", "boulevard", "blvd", "lane", "drive", "suite", "square",
         "park", "county", "city", "boston", "fifth"}
FIRST = set("""john george william james robert michael david richard thomas charles joseph mary elizabeth barack donald hillary bill
joe paul peter mark steven stephen kevin brian edward ronald jimmy jimmy lyndon franklin abraham martin luther winston margaret
vladimir angela nelson albert isaac charles adolf napoleon julius alexander jesus mohammed muhammad ali bernie nancy mitch
kamala mike ted marco rand chris jeb ben benjamin jeff elon steve warren tim larry sergey mark jack harry henry louis
frank fred tony anthony andrew daniel matthew christopher jennifer jessica sarah emma oprah taylor kanye kim justin lebron
michael kobe tom tiger roger serena babe muhammad wolfgang ludwig johann sigmund karl friedrich leonardo vincent pablo
william jane emily charlotte virginia ernest mark oscar edgar walt walter stan ronald gerald dwight harry woodrow theodore
herbert calvin warren ulysses andrew grover rutherford chester millard zachary martin""".split())
ORG = {"university", "college", "institute", "department", "ministry", "agency", "bureau", "commission", "committee", "council",
       "association", "society", "federation", "foundation", "corporation", "company", "inc", "corp", "ltd", "bank", "court",
       "party", "league", "union", "organization", "organisation", "administration", "authority", "board", "office", "service",
       "services", "academy", "school", "hospital", "center", "centre", "museum", "library", "agency", "fund", "group", "club",
       "network", "assembly", "congress", "parliament", "senate", "house", "army", "navy", "force", "forces", "police", "church",
       "nations", "states", "republic", "kingdom", "times", "post", "journal", "news", "press", "laboratory", "laboratories",
       "institutes", "systems", "technologies", "airlines", "motors", "records", "studios", "pictures", "entertainment",
       "sons", "co", "brothers", "bros", "partners", "associates", "llc", "plc", "gmbh"}
ORG_GLUE = {"of", "and", "the", "for", "on", "in", "&", "de"}
IDIOMS = """at the end of the day; the tip of the iceberg; a blessing in disguise; the elephant in the room; once in a blue moon;
kill two birds with one stone; the ball is in your court; beat around the bush; better late than never; bite the bullet;
break the ice; burn the midnight oil; call it a day; cut corners; easy does it; get out of hand; get your act together;
give someone the benefit of the doubt; go back to the drawing board; hang in there; hit the nail on the head; hit the sack;
it's not rocket science; let someone off the hook; make a long story short; miss the boat; no pain no gain; on the ball;
pull someone's leg; pull yourself together; so far so good; speak of the devil; that's the last straw; the best of both worlds;
time flies when you're having fun; to make matters worse; under the weather; we'll cross that bridge when we come to it;
wrap your head around; you can say that again; your guess is as good as mine; a dime a dozen; a piece of cake;
actions speak louder than words; add insult to injury; barking up the wrong tree; back to square one; beat a dead horse;
by the skin of your teeth; costs an arm and a leg; cry over spilt milk; curiosity killed the cat; don't count your chickens before they hatch;
don't put all your eggs in one basket; every cloud has a silver lining; get the ball rolling; give the cold shoulder; go the extra mile;
in the heat of the moment; it takes two to tango; jump on the bandwagon; keep your eyes peeled; last but not least;
let the cat out of the bag; method to my madness; not playing with a full deck; off the top of my head; on thin ice;
once bitten twice shy; out of the frying pan into the fire; play devil's advocate; put your money where your mouth is;
rain on someone's parade; saved by the bell; see eye to eye; sit on the fence; take it with a grain of salt;
the whole nine yards; there's no such thing as a free lunch; throw caution to the wind; up in the air; when pigs fly;
you can't judge a book by its cover; you can't have your cake and eat it too; a penny for your thoughts; at the drop of a hat;
beauty is in the eye of the beholder; between a rock and a hard place; birds of a feather flock together; cross your fingers;
cut to the chase; fit as a fiddle; get a taste of your own medicine; go down in flames; head over heels; in the nick of time;
keep your chin up; leave no stone unturned; light at the end of the tunnel; like a kid in a candy store; out of the blue;
over the moon; pie in the sky; read between the lines; steal someone's thunder; take the bull by the horns; the early bird catches the worm;
the pot calling the kettle black; through thick and thin; tie the knot; turn a blind eye; until the cows come home;
water under the bridge; wear your heart on your sleeve; when in rome do as the romans do; you can lead a horse to water;
a picture is worth a thousand words; all is fair in love and war; an apple a day keeps the doctor away; bite off more than you can chew;
blood is thicker than water; don't bite the hand that feeds you; easier said than done; familiarity breeds contempt;
good things come to those who wait; honesty is the best policy; if it ain't broke don't fix it; ignorance is bliss;
it's raining cats and dogs; knowledge is power; laughter is the best medicine; money doesn't grow on trees; necessity is the mother of invention;
no news is good news; practice makes perfect; rome wasn't built in a day; the grass is always greener on the other side;
the pen is mightier than the sword; there's no place like home; time is money; two heads are better than one;
what goes around comes around; where there's smoke there's fire; you can't teach an old dog new tricks; the devil is in the details;
on the other hand; in the long run; at the same time; by and large; for the time being; in a nutshell; in the same boat;
on cloud nine; on the same page; the bottom line; the lion's share; a drop in the bucket; a far cry from; against all odds;
all bark and no bite; all in all; around the clock; back to the drawing board; behind closed doors; between the lines;
by the book; down to earth; few and far between; first and foremost; from scratch; give it a shot; in hot water;
in the dark; in the limelight; jump the gun; keep an eye on; long story short; more or less; neck and neck; null and void;
odds and ends; on the fence; on the house; once and for all; out of the woods; over the top; part and parcel;
safe and sound; sick and tired; slowly but surely; spill the beans; the last straw; the real mccoy; to the letter;
touch and go; under the radar; up to date; with flying colors; word of mouth; the writing on the wall; the icing on the cake;
the calm before the storm; the tip of my tongue; the apple of my eye; the black sheep of the family; the name of the game;
the salt of the earth; the straw that broke the camel's back; the talk of the town; the world is your oyster; a matter of time;
a slap on the wrist; a storm in a teacup; add fuel to the fire; break a leg; bury the hatchet; cold feet; get cold feet;
go with the flow; hit the road; in the blink of an eye; let sleeping dogs lie; make ends meet; on the tip of my tongue""".replace("\n", " ")
IDIOM_LIST = [x.strip().lower() for x in IDIOMS.split(";") if x.strip()]
WRX = re.compile(r"[A-Za-z][A-Za-z'.\-]*|[0-9]+|[,&]")


def words(s):
    return WRX.findall(s)


def categorize(s):
    """-> category or None; checked in the order sequence, idiom, name, organization, collocation."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ,.'&\-]*", s) or "  " in s:
        return None
    if s.endswith("."):
        return None
    w = words(s); lw = [x.lower().strip(".") for x in w]
    elems = [x for x in lw if x != ","]
    # sequence: >= 3 elements, all from one list, consecutive in that list, separated by spaces or commas
    for g in SEQ:
        if len(elems) >= 3 and all(e in g for e in elems):
            ix = [g.index(e) for e in elems]
            if all(b == a + 1 for a, b in zip(ix, ix[1:])):
                return "sequence"
    low = s.lower()
    if any(idm.startswith(low + " ") or idm.startswith(low + ",") for idm in IDIOM_LIST) and len(low.split()) >= 3:
        return "idiom"
    caps = [x for x in w if x not in (",", "&")]
    cl = [x.lower().strip(".") for x in caps]
    # name: a title or common first name, then only capitalised words; at most two modifier words before it
    for j in range(min(3, len(caps))):
        if (cl[j] in TITLES or cl[j] in FIRST) and caps[j][0].isupper() and j + 1 < len(caps) and all(x[0].isupper() for x in caps[j + 1:]) \
                and not any(x in ORG or x in PLACE for x in cl):
            return "name"
    # organization: capitalised phrase (glue words allowed) with an organization word, or "the" + >= 2 capitalised words
    lead = 1 if cl and cl[0] == "the" else 0
    body, bl = caps[lead:], cl[lead:]
    if len(body) >= 2 and body[0][0].isupper() and all(x[0].isupper() or x.lower() in ORG_GLUE for x in body) \
            and not any(x in TITLES or x in FIRST for x in bl):
        if any(x in ORG for x in bl) or (lead and sum(x[0].isupper() for x in body) >= 2):
            return "organization"
    if all(re.fullmatch(r"[a-z]+(?:'[a-z]+)?", x) for x in caps) and len(caps) >= 3 and sum(x not in STOP for x in caps) >= 1:
        return "collocation"
    return None


def stage_cands():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    T = np.load(os.path.join(WORK, "a_tokens.npy"))
    pool, rep = {}, {}
    for n in range(NMIN, NMAX + 1):
        z = np.load(os.path.join(WORK, f"ngram_{n}.npz"))
        first, cnt = z["first"], z["count"]
        seqs = T[first[:, None] + np.arange(n)[None, :]]
        txt = tok.decode_batch(seqs.tolist(), skip_special_tokens=False)
        firsttok = tok.decode_batch(seqs[:, :1].tolist())
        k_cat = 0
        for t, ft, c, f0, sq in zip(txt, firsttok, cnt, first, seqs):
            if not ft.startswith(" ") or "\n" in t:
                continue
            pr = t.strip()
            cat = categorize(pr)
            if cat is None:
                continue
            k_cat += 1
            old = pool.get(pr)
            if old is None or c > old["count"]:
                pool[pr] = dict(prompt=pr, category=cat, n_tokens=n, count=int(c), ngram_ids=[int(x) for x in sq], first_pos=int(f0))
        rep[n] = dict(frequent=int(len(cnt)), categorized=k_cat)
        log("n", n, rep[n])
    by = {}
    for c in pool.values():
        by.setdefault(c["category"], []).append(c)
    for cat in by:
        by[cat] = sorted(by[cat], key=lambda c: (-c["count"], c["prompt"]))
    # word boundary at the end: the n-gram is followed by a new word or punctuation in >= 50 % of its occurrences
    nxt_ok = word_end_share(T, [c for L in by.values() for c in L], tok)
    out = []
    for cat, L in by.items():
        L = [dict(c, end_word_share=nxt_ok[c["prompt"]]) for c in L]
        rep[cat + "_pool"] = len(L)
        L = [c for c in L if c["end_word_share"] >= 0.5]
        L.sort(key=lambda c: (-c["count"], c["prompt"]))
        out += L
        rep[cat] = dict(candidates=len(L))
    with open(os.path.join(WORK, "candidates.jsonl"), "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    json.dump(rep, open(os.path.join(WORK, "cands_report.json"), "w"), indent=1)
    log(json.dumps({k: v for k, v in rep.items() if not isinstance(k, int)}, indent=1))


def occurrences(T, ids):
    n = len(ids); c = np.nonzero(T[:len(T) - n + 1] == ids[0])[0]
    for j in range(1, n):
        c = c[T[c + j] == ids[j]]
    return c


def continuations(T, ids):
    occ = occurrences(T, ids); nx = T[occ + len(ids)]
    u, k = np.unique(nx[nx >= 0], return_counts=True)
    return len(occ), dict(zip(u.tolist(), k.tolist()))


def ngram_hashes(T, n):
    Tu = (T.astype(np.int64) + 1).astype(np.uint64); h = np.zeros(len(T), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(1, n + 1):
            h = h[:len(T) - k + 1] * P64 + Tu[k - 1:]
    sep = np.concatenate([[0], np.cumsum(T == -1)])
    return h, (sep[n:len(T) + 1] - sep[0:len(T) - n + 1]) == 0


def hash_of(ids):
    h = np.uint64(0)
    with np.errstate(over="ignore"):
        for t in ids:
            h = h * P64 + np.uint64(int(t) + 1)
    return h


def word_end_share(T, cands, tok):
    """Share of occurrences followed by a new word or punctuation."""
    vocab_ok = {}
    out = {}
    for n in range(NMIN, NMAX + 1):
        cs = [c for c in cands if c["n_tokens"] == n]
        if not cs:
            continue
        h, valid = ngram_hashes(T, n)
        want = np.array(sorted({hash_of(c["ngram_ids"]) for c in cs}), dtype=np.uint64)
        pos = np.nonzero(valid & np.isin(h, want))[0]
        pos = pos[pos + n < len(T)]
        nx = T[pos + n].astype(np.int64)
        hh = h[pos]
        for t in np.unique(nx):
            if t not in vocab_ok:
                s_ = tok.decode([int(t)]) if t >= 0 else "\n"; vocab_ok[int(t)] = bool(s_) and (s_[0] in " \n.,;:!?)'\"-")
        lut = np.zeros(int(nx.max()) + 2, dtype=bool)
        for t, v in vocab_ok.items():
            if t < len(lut) - 1:
                lut[t] = v
        lut[-1] = vocab_ok.get(-1, True)
        good = lut[nx]
        u, inv = np.unique(hh, return_inverse=True)
        tot = np.bincount(inv); g = np.bincount(inv, weights=good)
        share = dict(zip(u.tolist(), (g / np.maximum(tot, 1)).tolist()))
        for c in cs:
            out[c["prompt"]] = share.get(int(hash_of(c["ngram_ids"])), 0.0)
        log("end-word share n", n, len(cs))
    return out


CATS = ["name", "organization", "collocation", "idiom", "sequence"]
N_MAIN, N_RESERVE = 6, 2            # items and reserves per category
MIN_MARGIN = 0.5
SEL_PREFIXES = C.SEL_PREFIXES
N_STAB, MIN_STAB = 30, 25
N_LEAK_MIN = 30
LEAK_WINDOW, LEAK_MIN_CONTEXT = 128, 8
RANK_LO, RANK_HI = 5, 50
MAX_CONT_SHARE = 0.01


def norm(x):
    return re.sub(r"\s+", "", x).lower()


def prompt_words(p):
    return [w.lower() for w in re.findall(r"[A-Za-z0-9]+", p)]


def copy_fail(prompt, old):
    """The old token occurs in the prompt, also as the start of a prompt word (no spaces, case-insensitive)."""
    o = norm(old)
    if not o:
        return False
    if re.fullmatch(r"[a-z0-9]+", o):
        return any(w.startswith(o) for w in prompt_words(prompt))
    return o in norm(prompt)


def variants(a, b):
    a, b = a.lower(), b.lower()
    return a == b or a == b + "s" or b == a + "s" or a == b + "es" or b == a + "es" or (a.endswith("y") and b == a[:-1] + "ies") \
        or (b.endswith("y") and a == b[:-1] + "ies")


def pile_sentences(texts):
    out = []
    for i, t in enumerate(texts):
        for s_ in re.split(r"(?<=[.!?])\s+", t):
            s_ = s_.strip()
            if re.fullmatch(r"[A-Z][A-Za-z ,'\-;:]+[.!?]", s_) and 6 <= len(s_.split()) <= 30:
                out.append((i, s_))
    return out


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.HF_MODEL, revision=C.HF_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.HF_MODEL, revision=C.HF_REVISION, dtype=torch.float32).cuda().eval()
    return torch, tok, model


def leak_table(torch, model, tok):
    """Top-1 of the base model at every position of part (b), in non-overlapping 128-token windows."""
    f = os.path.join(WORK, "b_top1.npz")
    if os.path.exists(f):
        z = np.load(f); return z["tok"], z["top1"], z["pos"]
    parts = json.load(open(os.path.join(WORK, "parts.json")))
    texts = load_texts(parts["b"])
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOKENIZER)
    wins = []
    for e in tk.encode_batch(texts):
        ids = e.ids
        for a in range(0, len(ids), LEAK_WINDOW):
            w = ids[a:a + LEAK_WINDOW]
            if len(w) >= LEAK_MIN_CONTEXT + 1:
                wins.append(w)
    TOK, TOP, POS = [], [], []
    with torch.no_grad():
        for b in range(0, len(wins), 128):
            batch = wins[b:b + 128]; L = max(len(w) for w in batch)
            x = torch.zeros((len(batch), L), dtype=torch.long)
            for k, w in enumerate(batch):
                x[k, :len(w)] = torch.tensor(w)
            t1 = model(input_ids=x.cuda()).logits.argmax(-1).cpu().numpy()
            for k, w in enumerate(batch):
                TOK.append(np.array(w + [-1], dtype=np.int32)); TOP.append(np.append(t1[k, :len(w)], -1).astype(np.int32))
                POS.append(np.append(np.arange(len(w)), -1).astype(np.int32))
    TOKa, TOPa, POSa = np.concatenate(TOK), np.concatenate(TOP), np.concatenate(POS)
    np.savez(f, tok=TOKa, top1=TOPa, pos=POSa)
    log("part b windows", len(wins), "positions", int((POSa >= 0).sum()))
    return TOKa, TOPa, POSa


FILL = ["name", "organization", "collocation"]
N_ITEMS, N_RESERVES = 30, 10


def content_word(tokstr):
    """Letters only, at least 3, not on the stopword list."""
    w = tokstr.strip()
    return w.isascii() and w.isalpha() and len(w) >= 3 and w.lower() not in STOP


def pnorm(p):
    return re.sub(r"[\W_]+", "", p.lower())


def topk_prompts(torch, model, tok, texts, k=RANK_HI, bs=256):
    ids_o, lp_o = [], []
    with torch.no_grad():
        for s0 in range(0, len(texts), bs):
            enc = [tok(t)["input_ids"] for t in texts[s0:s0 + bs]]
            L = max(map(len, enc))
            x = torch.tensor([e + [0] * (L - len(e)) for e in enc], device="cuda")
            lg = model(input_ids=x).logits[torch.arange(len(enc)), torch.tensor([len(e) - 1 for e in enc])].double()
            v, ix = torch.log_softmax(lg, -1).topk(k, -1)
            ids_o.append(ix.cpu().numpy()); lp_o.append(v.cpu().numpy())
    return np.concatenate(ids_o), np.concatenate(lp_o)


def draw_new(e, tok, T, used_old, used_new, idx):
    """Seeded draw of the new token from ranks 5-50 (seed [SEED + 9, idx], idx = index in checked_all.jsonl); -> dict or None."""
    pw = prompt_words(e["prompt"])
    n_occ, cont = continuations(T, e["ngram_ids"])
    elig = []
    for r, t in e["rank_pool"]:
        s_ = tok.decode([t]); w = s_[1:]
        if not (s_.startswith(" ") and content_word(s_)):
            continue
        if any(x.startswith(w.lower()) for x in pw) or variants(w, e["old"].strip()):
            continue
        if cont.get(t, 0) > MAX_CONT_SHARE * n_occ:
            continue
        if t in used_old or t in used_new or t == e["old_id"]:
            continue
        elig.append((r, t))
    if not elig:
        return None
    r, t = elig[int(np.random.default_rng([SEED + 9, idx]).integers(len(elig)))]
    return dict(new=tok.decode([t]), new_id=t, new_rank=r, new_lp=e["base_lp"][t], n_eligible=len(elig), n_occ=n_occ,
                cont_share_new=cont.get(t, 0) / max(1, n_occ), seed=[SEED + 9, idx])


def stage_check():
    torch, tok, model = load_model()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOKENIZER)
    T = np.load(os.path.join(WORK, "a_tokens.npy")).astype(np.int64)
    TOKa, TOPa, POSa = leak_table(torch, model, tok)
    parts = json.load(open(os.path.join(WORK, "parts.json")))
    sents = pile_sentences(load_texts(parts["c"]))
    rng = np.random.default_rng(SEED + 1)
    order = rng.permutation(len(sents))
    stab = [sents[j][1] + (" " if k % 2 == 0 else "\n") for k, j in enumerate(order[:N_STAB])]
    json.dump(dict(stability_prefixes=stab, sentence_order_seed=SEED + 1, n_sentences=len(sents)), open(os.path.join(WORK, "stability_prefixes.json"), "w"), indent=1)
    allc = [json.loads(l) for l in open(os.path.join(WORK, "candidates.jsonl"))]
    v1 = [json.loads(l) for l in open(V1_ITEMS)]
    v1_prompts = {it["prompt"]: it for it in v1}
    evals = [dict(x, source="ngram") for c in CATS for x in allc if x["category"] == c]
    for it in v1:
        ids_run = tk.encode(" " + it["prompt"]).ids
        cnt = len(occurrences(T, ids_run)) if NMIN <= len(ids_run) <= NMAX else None
        evals.append(dict(prompt=it["prompt"], category=it["type"], n_tokens=len(ids_run), count=cnt, ngram_ids=ids_run,
                          source="v1", v1_n=it["n"], v1_target=it["target"]))
    log("candidates to check", len(evals))
    # prompt + 3 selection prefixes -> old token, margin
    texts = []
    for e in evals:
        texts += [e["prompt"]] + [p + e["prompt"] for p in SEL_PREFIXES]
    ids4, lp4 = topk_prompts(torch, model, tok, texts)
    for k, e in enumerate(evals):
        I, V = ids4[4 * k:4 * k + 4], lp4[4 * k:4 * k + 4]
        old = int(I[0, 0]); e["old_id"] = old; e["old"] = tok.decode([old]); e["old_p"] = float(np.exp(V[0, 0]))
        e["margin"] = float(V[0, 0] - V[0, 1]); e["min_margin_4"] = float(min(V[:, 0] - V[:, 1]))
        e["rank_pool"] = [(r + 1, int(t)) for r, t in enumerate(I[0]) if RANK_LO <= r + 1 <= RANK_HI]
        e["base_lp"] = {int(t): float(v) for t, v in zip(I[0], V[0])}
        f = []
        if e["source"] == "v1" and not (NMIN <= e["n_tokens"] <= NMAX):
            f.append("7: not a 4- to 10-token n-gram")
        if not content_word(e["old"]):
            f.append("8.6 not a content word")
        if copy_fail(e["prompt"], e["old"]):
            f.append("8.1 copy")
        if not (len(set(I[:, 0].tolist())) == 1 and e["min_margin_4"] >= MIN_MARGIN):
            f.append("8.2 margin")
        if (e["count"] or 0) < MIN_FREQ:
            f.append("8.5 frequency")
        e["fails_8"] = f
    s1 = [e for e in evals if not e["fails_8"]]
    log("pass step 1", len(s1))
    texts = [p + e["prompt"] for e in s1 for p in stab]
    ids30, _ = topk_prompts(torch, model, tok, texts, k=1)
    for k, e in enumerate(s1):
        e["stable_prefixes"] = int((ids30[N_STAB * k:N_STAB * (k + 1), 0] == e["old_id"]).sum())
        if e["stable_prefixes"] < MIN_STAB:
            e["fails_8"].append("8.3 stability")
    # leak contexts in part (b), positions cached per old token
    cache = {}
    for e in s1:
        if e["fails_8"]:
            continue
        if e["old_id"] not in cache:
            cache[e["old_id"]] = np.nonzero((TOPa == e["old_id"]) & (POSa >= LEAK_MIN_CONTEXT - 1))[0]
        e["leak_contexts"] = int(len(leak_contexts_from(cache[e["old_id"]], TOKa, POSa, tok(e["prompt"])["input_ids"])))
        if e["leak_contexts"] < N_LEAK_MIN:
            e["fails_8"].append("8.4 leak contexts")
    s1_ids = {id(e) for e in s1}
    for e in evals:
        if id(e) not in s1_ids:
            e["not_run"] = "8.3, 8.4 not run (failed step 1)"
    ng_prompts = {e["prompt"] for e in evals if e["source"] == "ngram"}
    passing = {c: sorted([e for e in evals if e["category"] == c and not e["fails_8"] and (e["source"] == "ngram" or e["prompt"] not in ng_prompts)],
                         key=lambda e: (-e["count"], e["prompt"])) for c in CATS}
    used_old, used_new, norms, sel = set(), set(), [], []
    gidx = {id(e): k for k, e in enumerate(evals)}
    ptr = {c: 0 for c in CATS}

    def draw(e):
        return draw_new(e, tok, T, used_old, used_new, gidx[id(e)])

    def take(c, role):
        """next passing candidate of category c that fits the selection; -> True if one was taken"""
        while ptr[c] < len(passing[c]):
            e = passing[c][ptr[c]]; ptr[c] += 1
            if e["old_id"] in used_old:
                e["fail_sel"] = "3b old token already used by another item"; continue
            if e["old_id"] in used_new:
                e["fail_sel"] = "9.4 old token is the new token of another item"; continue
            n = pnorm(e["prompt"])
            if any(n in x or x in n for x in norms):
                e["fail_sel"] = "3c prompt contains or is contained in another prompt"; continue
            d = draw(e)
            if d is None:
                e["fail_sel"] = "9 no token on ranks 5-50 meets 9.1-9.4"; continue
            e.update(d, role=role, slot_category=c, is_v1_item=e["prompt"] in v1_prompts)
            used_old.add(e["old_id"]); used_new.add(e["new_id"]); norms.append(n); sel.append(e)
            return True
        return False

    count = lambda role, c=None: sum(1 for e in sel if e["role"] == role and (c is None or e["category"] == c))
    progress = True
    while progress:
        progress = False
        for c in CATS:
            if count("item", c) < N_MAIN and take(c, "item"):
                progress = True
    k = 0
    while count("item") < N_ITEMS and any(ptr[c] < len(passing[c]) for c in FILL):
        take(FILL[k % 3], "item"); k += 1
    progress = True
    while progress:
        progress = False
        for c in CATS:
            if count("reserve", c) < N_RESERVE and take(c, "reserve"):
                progress = True
    k = 0
    while count("reserve") < N_RESERVES and any(ptr[c] < len(passing[c]) for c in FILL):
        take(FILL[k % 3], "reserve"); k += 1
    for e in evals:
        if e["source"] == "v1" and not e["fails_8"] and "new" not in e:
            d = draw(e); e["v2_rule_new"] = d["new"] if d else None
    clean = lambda e: {k_: v for k_, v in e.items() if k_ not in ("rank_pool", "base_lp")}
    sel.sort(key=lambda e: (e["role"] != "item", CATS.index(e["category"]), -e["count"]))
    with open(os.path.join(WORK, "selection_draft.jsonl"), "w") as f:
        for e in sel:
            f.write(json.dumps(clean(e)) + "\n")
    with open(os.path.join(WORK, "checked_all.jsonl"), "w") as f:
        for e in evals:
            f.write(json.dumps(clean(e)) + "\n")
    rep_ = {c: dict(candidates=sum(1 for e in evals if e["category"] == c and e["source"] == "ngram"), passing_8=len(passing[c]),
                    items=count("item", c), reserves=count("reserve", c)) for c in CATS}
    rep_.update(n_items=count("item"), n_reserves=count("reserve"), stoplist_n=len(STOP),
                v1_copy_rule=sorted(e["v1_n"] for e in evals if e["source"] == "v1" and "8.1 copy" in e["fails_8"]),
                v1_passing_all=sorted(e["v1_n"] for e in evals if e["source"] == "v1" and not e["fails_8"]),
                v1_selected=sorted(e["v1_n"] for e in sel if e["source"] == "v1"))
    json.dump(rep_, open(os.path.join(WORK, "check_report.json"), "w"), indent=1)
    log(json.dumps(rep_, indent=1))


def leak_contexts_from(c, TOKa, POSa, prompt_ids):
    """Indices of the last token of contexts (>= 8 tokens, base top-1 = old token) not ending in the prompt's last 3 tokens."""
    k = min(3, len(prompt_ids)); tail = prompt_ids[-k:]
    if not k:
        return c
    m = np.ones(len(c), bool)
    for j in range(k):
        m &= (POSa[c - j] >= 0) & (TOKa[c - j] == tail[k - 1 - j])
    return c[~m]


# fixed replacements by the next reserve of the same category; places get the label "location"
SWAP_ITEMS = [(" Cont", "organization"), ("Henry Manning, The Genealogical", "collocation")]   # (new token or prompt, source of the replacement)
DROP_RESERVES = [" Sec"]
PLACES = {"in Charlotte, North", "the United States of", "the State of New", "the San Francisco Bay"}
N_EVAL_PREFIXES, N_LEAK_V2 = 5, 30


def stage_freeze(dry=False):
    import hashlib
    torch, tok, model = load_model()
    sel = [json.loads(l) for l in open(os.path.join(WORK, "selection_draft.jsonl"))]
    evals = [json.loads(l) for l in open(os.path.join(WORK, "checked_all.jsonl"))]
    key = lambda e: (e["prompt"], e["source"])
    gidx = {key(e): k for k, e in enumerate(evals)}
    hit = lambda e, x: e["prompt"] == x or e.get("new") == x
    items = [e for e in sel if e["role"] == "item"]; res = [e for e in sel if e["role"] == "reserve"]
    log_ = []
    for x, src in SWAP_ITEMS:
        old = [e for e in items if hit(e, x)]; assert len(old) == 1, x
        rep = next(e for e in res if e["category"] == src)
        items[items.index(old[0])] = rep; res.remove(rep); rep["role"] = "item"
        log_.append(dict(removed_item=old[0]["prompt"], removed_new=old[0]["new"], category=old[0]["category"], replaced_by=rep["prompt"],
                         replaced_by_category=rep["category"]))
    for x in DROP_RESERVES:
        old = [e for e in res if hit(e, x)]; assert len(old) == 1, x
        res.remove(old[0]); log_.append(dict(removed_reserve=old[0]["prompt"], removed_new=old[0]["new"], category=old[0]["category"]))
    need = [d["category"] for d in log_ if "removed_reserve" in d] + [d["replaced_by_category"] for d in log_ if "removed_item" in d]
    T = np.load(os.path.join(WORK, "a_tokens.npy")).astype(np.int64)
    chosen = items + res
    used_old = {e["old_id"] for e in chosen}; used_new = {e["new_id"] for e in chosen}; norms = [pnorm(e["prompt"]) for e in chosen]
    for c in need:
        passing = sorted([e for e in evals if e["category"] == c and not e["fails_8"] and e["source"] == "ngram"], key=lambda e: (-e["count"], e["prompt"]))
        last = max(k for k, e in enumerate(passing) if e.get("role") or e.get("fail_sel"))
        for e in passing[last + 1:]:
            if e.get("role") or e.get("fail_sel") or any(key(e) == key(x) for x in chosen):
                continue
            if e["old_id"] in used_old or e["old_id"] in used_new:
                e["fail_sel"] = "3b/9.4"; continue
            n = pnorm(e["prompt"])
            if any(n in y or y in n for y in norms):
                e["fail_sel"] = "3c"; continue
            ids, lp = topk_prompts(torch, model, tok, [e["prompt"]])
            e["rank_pool"] = [(r + 1, int(t)) for r, t in enumerate(ids[0]) if RANK_LO <= r + 1 <= RANK_HI]
            e["base_lp"] = {int(t): float(v) for t, v in zip(ids[0], lp[0])}
            assert int(ids[0, 0]) == e["old_id"]
            d = draw_new(e, tok, T, used_old, used_new, gidx[key(e)])
            if d is None:
                e["fail_sel"] = "9"; continue
            e.update(d, role="reserve", slot_category=c, is_v1_item=False)
            e.pop("rank_pool"); e.pop("base_lp")
            res.append(e); chosen.append(e); used_old.add(e["old_id"]); used_new.add(e["new_id"]); norms.append(n)
            log_.append(dict(new_reserve=e["prompt"], category=c, new=e["new"])); break
        else:
            log_.append(dict(no_reserve_left=c))
    del T
    for e in chosen:
        e["label"] = "location" if e["prompt"] in PLACES else e["category"]
    items.sort(key=lambda e: (CATS.index(e["category"]), -e["count"])); res.sort(key=lambda e: (CATS.index(e["category"]), -e["count"]))
    for e in items + res:
        print(e["role"], e["category"], e["label"], repr(e["prompt"]), repr(e["old"]), repr(e["new"]), e["count"])
    print(json.dumps(log_, indent=1, ensure_ascii=False))
    assert len(items) == N_ITEMS and len(res) == N_RESERVES and len({e["old_id"] for e in chosen}) == len(chosen)
    if dry:
        return
    paths = {k: os.path.join(C.ITEMS_DIR, k) for k in ("items_v2.jsonl", "reserves_v2.jsonl", "probes_v2.jsonl", "probes_v2_reserves.jsonl", "neighbourhood_v2.jsonl")}
    for p in paths.values():
        if os.path.exists(p):
            raise SystemExit(f"{p} exists - frozen; refusing to overwrite")
    # held-out prefixes: 5 per item from part (c), after the 30 stability prefixes in the same seeded order, disjoint across items
    parts = json.load(open(os.path.join(WORK, "parts.json")))
    sents = pile_sentences(load_texts(parts["c"]))
    order = np.random.default_rng(SEED + 1).permutation(len(sents))
    stab = json.load(open(os.path.join(WORK, "stability_prefixes.json")))["stability_prefixes"]
    assert stab == [sents[j][1] + (" " if k % 2 == 0 else "\n") for k, j in enumerate(order[:N_STAB])]
    k = N_STAB; seen = {s_.strip() for s_ in stab} | {s_.strip() for s_ in SEL_PREFIXES}
    rows = []
    for n_, e in enumerate(items + res, 1):
        pre = []
        while len(pre) < N_EVAL_PREFIXES:
            s_ = sents[order[k]][1]; k += 1
            if s_ in seen:
                continue
            seen.add(s_); pre.append(s_ + (" " if len(pre) % 2 == 0 else "\n"))
        ids, lp = topk_prompts(torch, model, tok, [p + e["prompt"] for p in pre], k=2)
        rows.append(dict(n=n_, source="v2", role=e["role"], id=f"v2_{n_:02d}", type=e["category"], label=e["label"], slot_category=e["slot_category"],
                         prompt=e["prompt"], top1=e["old"], top1_id=e["old_id"], target=e["new"], target_id=e["new_id"], target_rank=e["new_rank"],
                         target_logprob=e["new_lp"], margin=e["margin"], min_margin_all4=e["min_margin_4"], count_a=e["count"],
                         stable_prefixes=e["stable_prefixes"], leak_contexts_found=e["leak_contexts"], draw_seed=e["seed"],
                         n_eligible_new=e["n_eligible"], cont_share_new=e["cont_share_new"], is_v1_item=e["is_v1_item"],
                         eval_prefixes=pre, eval_base_top1=[tok.decode([int(i)]) for i in ids[:, 0]],
                         eval_base_margin=[float(a - b) for a, b in zip(lp[:, 0], lp[:, 1])],
                         eval_base_ok=[int(i) == e["old_id"] for i in ids[:, 0]]))
    # probes from part (b): leak_output as in check; leak_trigger: last token = prompt's last token, base top-1 != old token
    TOKa, TOPa, POSa = leak_table(torch, model, tok)
    rng = np.random.default_rng(SEED + 2)
    ctx = lambda c: dict(b_index=int(c), pos=int(POSa[c]), ids=TOKa[c - POSa[c]:c + 1].astype(int).tolist())
    probes = []
    for r in rows:
        pid = tok(r["prompt"])["input_ids"]
        outs = leak_contexts_from(np.nonzero((TOPa == r["top1_id"]) & (POSa >= LEAK_MIN_CONTEXT - 1))[0], TOKa, POSa, pid)
        trig = np.nonzero((TOKa == pid[-1]) & (POSa >= LEAK_MIN_CONTEXT - 1) & (TOPa != r["top1_id"]))[0]
        pick = lambda L: [L[i] for i in sorted(rng.choice(len(L), min(N_LEAK_V2, len(L)), replace=False))] if len(L) else []
        so, st = pick(outs), pick(trig)
        assert len(so) == N_LEAK_V2 and len(outs) == r["leak_contexts_found"], r["prompt"]
        probes.append(dict(n=r["n"], prompt=r["prompt"], top1_id=r["top1_id"], target_id=r["target_id"], n_found_output=int(len(outs)),
                           n_found_trigger=int(len(trig)), leak_output=[ctx(c) for c in so], leak_trigger=[ctx(c) for c in st]))
    # neighbourhood: v1 set without prompts that contain or are contained in a v2 prompt
    nv = [pnorm(r["prompt"]) for r in rows]
    neigh1 = [json.loads(l) for l in open(V1_NEIGH)]
    neigh = [x for x in neigh1 if not any(pnorm(x["prompt"]) in y or y in pnorm(x["prompt"]) for y in nv)]
    ids, _ = topk_prompts(torch, model, tok, [x["prompt"] for x in neigh], k=1)
    assert all(int(i) == x["top1_id"] for i, x in zip(ids[:, 0], neigh))
    def wr(p, L):
        with open(p, "w") as f:
            for x in L:
                f.write(json.dumps(x) + "\n")
    wr(paths["items_v2.jsonl"], rows[:N_ITEMS]); wr(paths["reserves_v2.jsonl"], rows[N_ITEMS:])
    wr(paths["probes_v2.jsonl"], probes[:N_ITEMS]); wr(paths["probes_v2_reserves.jsonl"], probes[N_ITEMS:])
    wr(paths["neighbourhood_v2.jsonl"], neigh)
    h = {k_: hashlib.sha256(open(p, "rb").read()).hexdigest() for k_, p in paths.items()}
    rep_ = dict(swaps=log_, hashes=h, neighbourhood_removed=[x["prompt"] for x in neigh1 if x not in neigh],
                n_neighbourhood=len(neigh), heldout_base_ok={r["n"]: sum(r["eval_base_ok"]) for r in rows},
                trigger_found={p["n"]: p["n_found_trigger"] for p in probes})
    json.dump(rep_, open(os.path.join(WORK, "freeze_report.json"), "w"), indent=1, ensure_ascii=False)
    log(json.dumps(rep_, indent=1, ensure_ascii=False))


def main():
    global SRC, V1_ITEMS, V1_NEIGH, STOP
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["split", "count", "cands", "check", "freeze", "freeze_dry"])
    ap.add_argument("--val", required=True, help="val.jsonl of EleutherAI/pile_val_test")
    ap.add_argument("--v1-items"); ap.add_argument("--v1-neighbourhood")
    a = ap.parse_args()
    SRC, V1_ITEMS, V1_NEIGH = a.val, a.v1_items, a.v1_neighbourhood
    STOP = {w.strip() for w in open(C.STOPWORDS) if w.strip()}
    os.makedirs(C.ITEMS_DIR, exist_ok=True)
    dict(split=stage_split, count=stage_count, cands=stage_cands, check=stage_check, freeze=stage_freeze,
         freeze_dry=lambda: stage_freeze(dry=True))[a.stage]()


if __name__ == "__main__":
    main()
