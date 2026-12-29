"""PLACECARD. Only masked ungraded synthetic texts reach the next reading."""
from pathlib import Path
import json, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import placecard_run as run
import midship_mask as previous_study
from gangway_mask import card, BITS
from placecard_run import rows, folder, pin, sha, read, setup, ARMS
from placecard_cases import deck


def known(i):
    old = previous_study.known(i)
    prior = [r for r in rows("records", "midship") if r["seed"] == i]
    assert len(prior) == 180
    for r in prior:
        if r["signature"] == "none": continue
        bit = "".join(str(r[b]) for b in BITS)
        assert old.setdefault(r["signature"], bit) == bit
    return old


def gather(h, i, write=False):
    d = folder(h, i)
    actor, nets, cfg, ref = run.assemble(h, i)
    assert read(d/"ready.json") == run.before(d,cfg,ref)
    del actor, nets
    old = known(i)
    fresh, labels, batch = {}, {}, {}
    for a in ARMS:
        for n, scene in enumerate(deck(i)):
            x, y = [run.checked(d, cfg, ref, a, n, phase) for phase in ("exam", "repeat")]
            assert x["proof"] == y["proof"]
            data = x["proof"]
            batch[a,n] = data, x["digest"], round(1000*x["seconds"]), round(1000*y["seconds"])
            key = "none"
            for (role, _), entry in zip(scene["turns"], data["history"], strict=True):
                text = entry["reply"]["text"]
                if role != "story" or not text: continue
                item = card("pagedirect"+str(scene["j"]//12), scene["j"], text)
                key = pin(item)
                if key not in old:
                    assert fresh.setdefault(key, item) == item
            labels[a,n] = key
    order = sorted(fresh, key=lambda q: pin((i, "placecard", q)))
    ranks = {key:j for j,key in enumerate(order, 1)}
    raw = "".join(json.dumps(dict(id=ranks[k], **fresh[k]), ensure_ascii=False)+"\n" for k in order).encode("utf8")
    dest = d/"cards.jsonl"
    assert dest.resolve() == dest
    if write and not dest.exists():
        with dest.open("xb") as f: f.write(raw)
    assert dest.read_bytes() == raw
    signature = sha(dest)
    print("PLACECARD cards", i, len(order), signature, flush=True)
    return cfg, batch, labels, old, ranks, signature


if __name__ == "__main__":
    setup()
    for n in sys.argv[2:]:
        gather(Path(sys.argv[1]), int(n), True)
