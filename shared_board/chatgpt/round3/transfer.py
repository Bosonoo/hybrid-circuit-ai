"""R3V. New mixed sessions and new wording. No teacher forcing."""
import hashlib
import json
from pathlib import Path
import random
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reference import mixed
from route_eval import Player, Routed, restore, weights, visit, Lines, PEOPLE, save
from stream_cfb import CFB
from compact import Compact


def pair_panel(seed=971039, size=64):
    rng = random.Random(seed)
    panel = []
    for _ in range(size):
        names = rng.sample(PEOPLE[24:], 2)
        roles = rng.sample(["dog", "cat"], 2)
        row = []
        for r, n in zip(roles, names):
            row.append((f"My {r}'s name is {n}.", f"Okay, your {r}'s name is {n}.", "tell", 0))
        for test in ("ordinary", "new_words", "blank"):
            for r, n in zip(roles, names):
                q = f"What is my {r}'s name?"
                if test == "new_words":
                    q = rng.choice([f"What's my {r} called?", f"Can you remind me of my {r}'s name?",
                                    f"Do you remember my {r}'s name?", f"Tell me the name of my {r}."])
                a = "I don't know." if test == "blank" else f"Your {r}'s name is {n}."
                row.append((q, a, test, 0))
        panel.append(row)
    return panel


def paired(player, panel, hook):
    scores = {}
    def observe(guesses, caps):
        stale = 0
        for transcript, world in zip(guesses, panel):
            stale += sum(transcript[i + 6] == world[i + 2][1] for i in range(2))
        scores["stale"] = stale
    result = visit(player, panel, hook=hook, boundaries=[6], collect=observe)
    result.update(scores)
    return result


def marks(row, ref):
    def pct(d):
        return d["mixed"]["percent"]
    flags = {key: pct(row)[key] >= pct(ref)[key] - 3 for key in ["known", "unknown", "all", "memory", "named"]}
    flags.update({k: row["two"]["percent"][k] >= 80 for k in ("ordinary", "new_words")})
    flags["blank"] = row["two"]["percent"]["blank"] >= 95 and row["two"]["stale"] == 0
    return flags


def signature(dataset):
    return hashlib.blake2b(json.dumps(dataset).encode(), digest_size=16).hexdigest()


def compact_ok():
    records = [json.loads((HERE / f"results/R3V/compact_{s}.json").read_text()) for s in [1, 2, 3]]
    return all(d["total"] == 3072 and d["changed"] == 0 for d in records)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data, pair = mixed(), pair_panel()
    Net = Compact if compact_ok() else Routed
    for s in (1, 2, 3):
        state = weights(s)
        record = dict(seed=s, implementation=Net.__name__, mixed=signature(data), two=signature(pair))
        for arm in "ACG":
            net = CFB(state, dev) if arm == "A" else Net(state, dev, restore(s, arm, dev))
            runner = Player(net, len(data))
            result = dict(mixed=visit(runner, data, hook=None if arm == "A" else Lines(data)),
                          two=paired(runner, pair, None if arm == "A" else Lines(pair)))
            record[arm] = result
            result["marks"] = marks(result, record["A"])
            save(f"results/R3V/transfer_{s}.json", record)
            print("saved", s, arm, flush=True)


if __name__ == "__main__":
    run()
