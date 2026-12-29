"""INTERMISSION. Only masked ungraded synthetic texts reach the next reading."""
from pathlib import Path
import json, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import intermission_run as run
from gangway_mask import previous, card, BITS
from intermission_run import rows, folder, pin, sha, read, setup, ARMS, deck


def known(i):
    old = previous(i)
    prior = [r for r in rows("trials", "gangway") if r["seed"] == i]
    assert len(prior) == 12
    for r in prior:
        if r["card"] == "none": continue
        bit = "".join(str(r[b]) for b in BITS)
        assert old.setdefault(r["card"], bit) == bit
    return old


def gather(h, i, write=False):
    d = folder(h, i)
    ref = run.reference(h, i)
    cfg = run.config(h, i, ref)
    assert read(d/"ready.json") == run.check(d, cfg, ref)
    old = known(i)
    fresh, labels, batch = {}, {}, {}
    for a in ARMS:
        for n, scene in enumerate(deck(i)):
            x, y = [run.sealed(d, cfg, ref, a, n, phase) for phase in ("exam", "repeat")]
            assert x["proof"] == y["proof"]
            data = x["proof"]["data"]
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
    order = sorted(fresh, key=lambda q: pin((i, "intermission", q)))
    ranks = {key:j for j,key in enumerate(order, 1)}
    raw = "".join(json.dumps(dict(id=ranks[k], **fresh[k]), ensure_ascii=False)+"\n" for k in order).encode("utf8")
    dest = d/"cards.jsonl"
    assert dest.resolve() == dest
    if write and not dest.exists():
        with dest.open("xb") as f: f.write(raw)
    assert dest.read_bytes() == raw
    signature = sha(dest)
    print("INTERMISSION cards", i, len(order), signature, flush=True)
    return cfg, batch, labels, old, ranks, signature


if __name__ == "__main__":
    setup()
    for n in sys.argv[2:]:
        gather(Path(sys.argv[1]), int(n), True)
