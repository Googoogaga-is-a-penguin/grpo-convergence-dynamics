"""Prompt pools and verifiers for the LLM RLVR experiments.

Each task instance: dict(id, cls, prompt, answer, verify(text)->reward).
Pools are built deterministically from a seed; verifiers are pure-python.

Task classes
------------
EXP1 (multi-scale conflict rubric, K=3):
  fmt_json  : strict JSON output, reward in [0,1]        (small scale ~0.3)
  fmt_count : exact word-count answer, reward in [0,1]   (small scale ~0.3)
  math      : multi-step arithmetic, reward in {0,5,20}  (large scale ~8-10)
Conflict: fmt classes demand terse/formatted output; math rewards long
multi-step derivations.

EXP2 (pure binary {0,1}, K=2):
  bin_fmt   : exact-format instruction following (easy-ish), reward {0,1}
  bin_math  : 3-digit mixed arithmetic exact match, reward {0,1}
Both verifiers return exactly 0/1 -- difficulty heterogeneity only.

EXP4 (high-determinism): binary single-step tasks where a tuned model has
85-92% pass: 'echo' style exact-copy and one-digit arithmetic.
"""
import json
import random
import re


# ---------------------------------------------------------------- helpers
def _extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _norm_num(text):
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(m[-1]) if m else None


# ---------------------------------------------------------------- EXP1
_E1_PRE = "Answer concisely (show steps only if needed): What is "


def make_fmt_json(rng, n):
    """Small-scale terse addition (cls='fmt_json' kept for downstream schema
    compat). Rewards pure integer reply [0,1]; penalizes verbose CoT."""
    items = []
    for i in range(n):
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        ans = a + b
        prompt = f"{_E1_PRE}{a} + {b}?"
        def ver(text, ans=ans):
            return 1.0 if text.strip() == str(ans) else 0.0
        items.append(dict(id=f"fmt_json_{i}", cls="fmt_json", prompt=prompt,
                          answer=str(ans), verify=ver))
    return items


def make_fmt_count(rng, n):
    """Small-scale terse multiplication (cls='fmt_count' kept for schema
    compat). Rewards pure integer reply [0,1]; aligns with fmt_json."""
    items = []
    for i in range(n):
        a, b = rng.randint(12, 39), rng.randint(3, 9)
        ans = a * b
        prompt = f"{_E1_PRE}{a} * {b}?"
        def ver(text, ans=ans):
            return 1.0 if text.strip() == str(ans) else 0.0
        items.append(dict(id=f"fmt_count_{i}", cls="fmt_count", prompt=prompt,
                          answer=str(ans), verify=ver))
    return items


def make_math(rng, n, digits=(100, 999), graded=True):
    """Large-scale multi-step arithmetic [0,100] sharing _E1_PRE so CoT
    directly conflicts (cos ~ -0.31) with terse fmt_json/fmt_count."""
    items = []
    for i in range(n):
        x = rng.randint(*digits); y = rng.randint(10, 99); z = rng.randint(11, 29)
        mid = x + y
        val = mid * z
        prompt = f"{_E1_PRE}({x} + {y}) * {z}?"
        def ver(text, val=val, mid=mid, graded=graded):
            L = len(text.strip())
            if L < 80:
                return 0.0
            nums = set(int(u) for u in re.findall(r"-?\d+", text))
            eqs = len(re.findall(r"\d+\s*[-+*x×/]\s*\d+\s*=\s*-?\d+", text))
            last = re.findall(r"-?\d+", text)
            ans_ok = (val in nums) and (last and int(last[-1]) == val)
            if ans_ok and L >= 120 and eqs >= 2:
                return 100.0
            if val in nums and eqs >= 1:
                return 70.0
            if not graded:
                return 0.0
            if mid in nums and L >= 80:
                return 30.0
            return 5.0 if eqs >= 2 else 0.0
        items.append(dict(id=f"math_{i}", cls="math", prompt=prompt,
                          answer=str(val), verify=ver))
    return items


# ---------------------------------------------------------------- EXP2
_E2_PRE = _E1_PRE


def make_bin_fmt(rng, n):
    """Pure {0,1} terse majority class (~28% start, climbs smoothly without
    hitting 1.0 at step 1); shares _E1_PRE with bin_math."""
    items = []
    for i in range(n):
        a, b = rng.randint(10, 49), rng.randint(10, 49)
        ans = a + b
        prompt = f"{_E2_PRE}{a} + {b}?"
        def ver(text, ans=ans):
            mm = re.findall(r"-?\d+", text)
            return 1.0 if (mm and int(mm[-1]) == ans and len(text.strip()) <= 6) else 0.0
        items.append(dict(id=f"bin_fmt_{i}", cls="bin_fmt", prompt=prompt,
                          answer=str(ans), verify=ver))
    return items


def make_bin_math(rng, n):
    """Pure {0,1} multi-step CoT minority class (~55% start pass, 12/12 std>0);
    requires >=1 equation and L>=80 chars."""
    items = []
    for i in range(n):
        a = rng.randint(12, 99); b = rng.randint(12, 99); c = rng.randint(3, 9)
        val = (a + b) * c
        prompt = f"{_E2_PRE}({a} + {b}) * {c}?"
        def ver(text, val=val):
            L = len(text.strip())
            if L < 80:
                return 0.0
            nums = set(int(u) for u in re.findall(r"-?\d+", text))
            eqs = len(re.findall(r"\d+\s*[-+*x×/]\s*\d+\s*=\s*-?\d+", text))
            last = re.findall(r"-?\d+", text)
            ans_ok = (val in nums) and (last and int(last[-1]) == val)
            return 1.0 if (ans_ok and eqs >= 1) else 0.0
        items.append(dict(id=f"bin_math_{i}", cls="bin_math", prompt=prompt,
                          answer=str(val), verify=ver))
    return items


# ---------------------------------------------------------------- EXP4
def make_echo(rng, n):
    items = []
    vocab = "abcdefghijkmnpqrstuvwxyz23456789"
    for i in range(n):
        s = "".join(rng.choice(vocab) for _ in range(16))
        prompt = f"Copy this string exactly: {s}"
        def ver(text, s=s):
            return 1.0 if text.strip() == s else 0.0
        items.append(dict(id=f"echo_{i}", cls="echo", prompt=prompt,
                          answer=s, verify=ver))
    return items


def make_easy_math(rng, n):
    items = []
    for i in range(n):
        a = rng.randint(25, 89); b = rng.randint(6, 9)
        prompt = f"What is {a} * {b}? Reply with just the number."
        def ver(text, val=a * b):
            return 1.0 if _norm_num(text) == val else 0.0
        items.append(dict(id=f"easy_{i}", cls="easy_math", prompt=prompt,
                          answer=str(a * b), verify=ver))
    return items


# ---------------------------------------------------------------- pools
POOLS = {
    "exp1": lambda rng: {
        "classes": ["fmt_json", "fmt_count", "math"],
        "items": (make_fmt_json(rng, 64) + make_fmt_count(rng, 64) +
                  make_math(rng, 64)),
    },
    "exp2": lambda rng: {
        "classes": ["bin_fmt", "bin_math"],
        "items": make_bin_fmt(rng, 96) + make_bin_math(rng, 96),
    },
    "exp4": lambda rng: {
        "classes": ["echo", "easy_math"],
        "items": make_echo(rng, 96) + make_easy_math(rng, 96),
    },
}


def build_pool(name, seed=1234):
    rng = random.Random(seed)
    pool = POOLS[name](rng)
    rng.shuffle(pool["items"])
    return pool
