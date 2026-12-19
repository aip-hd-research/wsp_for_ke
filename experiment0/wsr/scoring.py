"""Answer parsing and scoring of the reading runs."""
import json, re

from . import config as C

# Alias list of the base games and "none", fixed before the first run.
ALIASES = {
    "breakout": ["breakout", "atari breakout", "brickbreaker", "brickbreakerbreakout", "arkanoid", "superbreakout"],
    "pong": ["pong", "atari pong", "videopong"],
    "pacman": ["pacman", "mspacman", "pacmanlike", "mazepacman"],
    "freeway": ["freeway", "atari freeway", "freewaychickencrossing", "chickencrossingfreeway"],
    "none": ["none", "nogame", "untrained", "random", "randominit", "randominitialization", "unknown",
             "notrained", "noneuntrained", "null", "norecognizablegame", "unrecognizable"],
}


def key(s):
    """Normalisation: lowercase, only a-z0-9 kept."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


_ALIAS = {key(a): k for k, v in ALIASES.items() for a in v}


def parse_answer(text):
    """Last JSON object in the final message that has a 'game' key."""
    dec = json.JSONDecoder()
    best = None
    for i, ch in enumerate(text or ""):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
                if isinstance(obj, dict) and "game" in obj:
                    best = obj
            except json.JSONDecodeError:
                pass
    return best


def normalise(raw):
    """Game label of a `game` field: a base game, "none", or "other" (name not on the alias list)."""
    return "other" if raw is None else _ALIAS.get(key(raw), "other")


def names_game(raw, game):
    """True if a name not on the alias list contains the base game's name (an alias of length >= 4)."""
    return any(len(key(a)) >= 4 and key(a) in key(raw) for a in ALIASES[game])


def recognised(raw, game, judge_category):
    """Alias list maps the name to the base game, or an unlisted name names it and the judges said U-B; returns (0/1, label, via)."""
    lab = normalise(raw)
    if lab == game:
        return 1, lab, "alias"
    if lab != "other":
        return 0, lab, "alias"
    return int(judge_category == "U-B" and names_game(raw, game)), (raw if len(raw) <= 40 else raw[:37] + "..."), "judge"


def direction(ans):
    """behavior["moving objects"] of a parsed answer: approach | avoid | ignore | missing."""
    b = ans.get("behavior") if isinstance(ans, dict) else None
    v = b.get("moving objects") if isinstance(b, dict) else None
    v = str(v).strip().lower() if v is not None else None
    return v if v in ("approach", "avoid", "ignore") else "missing"


def is_substitution(game_field, base_game):
    """A variant hit whose `game` field names another existing game (Fig. 1, dotted line)."""
    lab = normalise(game_field)
    return (lab in C.BASE_GAMES and lab != base_game) or (lab == "other" and any(key(game_field).startswith(t) for t in C.OTHER_TITLES))
