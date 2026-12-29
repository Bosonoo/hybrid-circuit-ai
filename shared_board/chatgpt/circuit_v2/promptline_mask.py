"""PROMPTLINE. Share masked meaning judgements on identical full story cards."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gangway_mask import previous, card, BITS, rows
from promptline_report import replay, run, folder, pin, sha, setup, ARMS
from promptline_run import r


def collect(h, i, write=False):
    header, tests, _ = replay(h, i, True)
    known = previous(i)
    fresh = {}
    keys = {}
    for a in ARMS:
        for n in r.cases.optical():
            story = tests[a, n]
            x = r.cases.deck(i)[n]
            assert story["facts"] == pin(x) and story["n"] == n
            record, = [answer["reply"] for answer, (k, line) in
                       zip(story["history"], x["turns"], strict=True) if k == "story"]
            key = "none"
            if record["text"]:
                value = card("pagedirect" + str(x["j"] // 12), x["j"], record["text"])
                key = pin(value)
                if key not in known:
                    assert fresh.setdefault(key, value) == value
            keys[a, n] = key
    order = sorted(fresh, key=lambda k: pin((i, "promptline", k)))
    rank = {key: j for j, key in enumerate(order, 1)}
    text = "".join(json.dumps(dict(id=rank[k], **fresh[k]), ensure_ascii=False) + "\n" for k in order)
    dest = folder(h, i) / "cards.jsonl"
    assert dest == dest.resolve()
    if write and not dest.exists():
        with dest.open("xb") as out:
            out.write(text.encode("utf8"))
    assert dest.read_bytes() == text.encode("utf8")
    header.update(new=len(rank), cards=sha(dest))
    print("PROMPTLINE cards", i, len(rank), header["cards"], flush=True)
    return header, tests, known, keys, rank


if __name__ == "__main__":
    setup()
    for seed in sys.argv[2:]:
        collect(Path(sys.argv[1]), int(seed), True)
