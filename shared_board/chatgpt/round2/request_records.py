"""Reconstruct the ordered drawing and typing inputs. Public mode uses no model or display."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json
from spatial_panels import PANELS,specification
from spatial_book import SHAPES,LOC,EVAL
from position_panels import sample,SALT as NEW
from page_report import review
from page_test import SALT as OX
from strength_test import SALT as OY
from tap_panels import SETS,QUIET,N,SALT,build
from tap_mark import decode,letters,score
from tap_report import totals
from contact_mark import count,unpack
from contact_panels import stimuli,COLOURS

OUT = HERE/"checks"/"requests"
DATA = HERE/"results"


def store(path,data,export):
    if export and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(data,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==data,path.name


def encode(o):
    return json.dumps(o,ensure_ascii=True,allow_nan=False,separators=(",",":"))


def stream(path,new,export):
    if new is not None:
        store(path,"".join(encode(x)+"\n" for x in new),export)
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def plan(row):
    if row["i"]<0:
        return ""
    if row["j"]<0:
        return SHAPES[row["i"]]
    return " ".join((SHAPES[row["i"]],LOC[row["r"]],SHAPES[row["j"]]))


def drawing(seed,original,export):
    sources = {}
    num = two = 0
    for study in ("O1","O1R","O1Rf","OX","OY"):
        root = DATA/("O1R" if study=="O1Rf" else study)
        first = study.startswith("O1")
        base = study=="O1R"
        runs = [a+str(seed) for a in "CG"]
        suffix = "_layout" if first else ""
        models = [load_json(root/f"{study}_{n}{suffix}_result.json") for n in runs]
        if first:
            examples = [load_json(root/(f"{study}_{n}_layout_examples.json" if study=="O1Rf"
                                        else f"{n}_first.json")) for n in runs]
        for k in (PANELS if first else ("H","WH")):
            salt = {"O1":140621,"O1R":140621,"O1Rf":NEW,"OX":OX,"OY":OY}[study]
            assert all(m["salt"]==salt for m in models)
            source = "O1" if base else study
            path = OUT/source/f"{seed}_{k}.txt"
            fresh = None
            if original is not None:
                gen = specification if source=="O1" else sample
                rebuilt,marker = gen(*original,seed,k,salt)
                assert marker==models[0][k]["inputs"]
                fresh = [dict(goal=plan(r),**r) for r in rebuilt]
            entries = stream(path,fresh,export)
            rows = []
            for rec in entries:
                r = rec.copy()
                assert r.pop("goal")==plan(r)
                rows.append(r)
            digest = hashlib.blake2b(json.dumps(rows,sort_keys=True).encode(),digest_size=12).hexdigest()
            assert all(digest==m[k]["inputs"] for m in models)
            if not base:
                assert digest not in sources
                sources[digest] = path
                num += len(rows)
            else:
                assert sources[digest]==path
            if k in ("D","H","WD","WH","L"):
                freq = Counter((r["i"],r["j"],r["r"]) for r in rows)
                assert set(freq)=={(i,j,t) for i,j in EVAL.tolist() for t in range(4)}
                assert set(freq.values())=={4}
            if first:
                for ex,model in zip(examples,models,strict=True):
                    assert model[k]["n"]==len(rows)
                    for z,i in enumerate((0,len(rows)//2)):
                        entry = ex[k]["normal"][z]
                        assert entry["q"]==rows[i]["lines"][-1] and entry["start"]==rows[i]["start"]
                        assert [q[z][0] for q in ex[k]["before"]]==rows[i]["lines"][:-1]
            else:
                modes = ("initial","revised","P","F","E","B","O","Z") if study=="OX" else (
                         "H0","P","K","W","B","E","BW","EW")
                assert len(rows)==320
                table = []
                for arm,model in zip("CG",models,strict=True):
                    panel = model[k]
                    assert panel["examples"]==[rows[0],rows[160]]
                    masks = {mode:review(panel[mode]) for mode in modes}
                    def flags(i):
                        return {m:"".join(str(int(x[i])) for x in a) for m,a in masks.items()}
                    table.append([flags(i) for i in range(len(rows))])
                for idx,r in enumerate(rows):
                    other = rows[(idx+160)%320]
                    assert (r["i"]!=other["i"])^(r["j"]!=other["j"])
                    assert [a for a,(u,v) in enumerate(zip(r["lines"],other["lines"],strict=True))
                            if u!=v]==[2]
                    entries[idx]["edited"] = 1 if r["i"]!=other["i"] else 2
                    for j,arm in enumerate("CG"):
                        entries[idx][arm] = table[j][idx]
                        if study=="OY":
                            for mode in ("H0","P"):
                                entries[idx][arm+"_radius_"+mode] = models[j][k][mode]["radii"][idx]
                stream(path.with_name(path.stem+"_marks.txt"),entries,export)
                two += len(rows)
    return num,two


def screen(seed):
    rng = np.random.default_rng([SALT+170,seed,ord("B")])
    target = rng.permutation(np.arange(N)%3)
    s = stimuli(rng,"B",target)
    styles = rng.integers(4,size=(N,3),dtype=np.int32)
    return [dict(centres=s.xy[i].tolist(),start=s.start[i].tolist(),
                 styles=styles[i].tolist(),colour=str(COLOURS[h]),target=int(h))
            for i,h in enumerate(target)]*2


def field_info(record):
    flags = record["live"]["field"]
    _,hit = count(unpack(flags["events"]),True)
    early = decode(record["opening"],record["opening_ticks"]).any(1)
    good = []
    for i,z in enumerate(flags["fields"]):
        want = [""]*3
        want[z["target"]] = record["targets"][i]
        good.append(bool(hit[i] and not early[i] and not flags["precontact"][i]
                         and not flags["after"][i] and z["chosen"]==[z["target"]] and z["text"]==want))
    assert sum(good)==flags["whole"]
    assert sum(x and y for x,y in zip(good[:N],good[N:],strict=True))==flags["pairs"]
    return good


def tap(seed,original,export):
    public = DATA/"K2"
    models = [load_json(public/f"K2_{arm}{seed}_tap_result.json") for arm in "CG"]
    ex = [load_json(public/f"{arm}{seed}_first.json") for arm in "CG"]
    for model in models:
        assert model["salt"]==SALT
        totals(model)
    if original is not None:
        from project import Spoken
        c = Spoken(original[0])
    screens = screen(seed)
    for k in SETS:
        path = OUT/"K2"/f"{seed}_{k}.txt"
        m = [model[k] for model in models]
        visual = k in ("M","click")
        entries = None
        if original is not None:
            book = build(*original,c,seed,k)
            assert book.fingerprint==m[0]["inputs"]
            entries = [dict(messages=list(r)) for r in zip(*book.lines,strict=True)]
            if visual:
                for i,row in enumerate(entries):
                    assert screens[i]["centres"]==book.world.screen.xy[i].tolist()
                    assert screens[i]["target"]==int(book.world.hue[i])
                    assert screens[i]["start"]==book.world.screen.start[i].tolist()
                    assert screens[i]["styles"]==book.world.styles[i].tolist()
                    row["screen"] = screens[i]
                entries[0]["world_digest"] = book.world.digest
        rows = stream(path,entries,export)
        assert len(rows)==2*N
        lines = list(map(list,zip(*(r["messages"] for r in rows),strict=True)))
        if visual:
            assert all(r["screen"]==s for r,s in zip(rows,screens,strict=True))
        for arm,model,spec in zip("CG",m,ex,strict=True):
            want = model["targets"]
            h = hashlib.blake2b(digest_size=12)
            h.update(encode([lines,want[:N],want[N:],model["old"]]).encode())
            if visual:
                h.update(rows[0]["world_digest"].encode())
            assert h.hexdigest()==model["inputs"]
            assert spec[k]["lines"]==rows[0]["messages"] and spec[k]["goal"]==want[0]
            opening = decode(model["opening"],model["opening_ticks"])
            live = model["live"]
            keys = decode(live["keys"])
            if k=="M":
                valid = field_info(model)
            elif k in QUIET:
                valid = ~opening.any(1)&~keys.any(1)
            else:
                valid = score(opening,keys,want)[1]
            for i,row in enumerate(rows):
                row.setdefault("wanted","" if k in QUIET else want[i])
                assert row["wanted"]==("" if k in QUIET else want[i])
                row[arm] = dict(early=letters(opening[i]),keys=letters(keys[i]),ok=bool(valid[i]))
                if k=="M":
                    event = live["field"]["fields"][i]
                    assert event["target"]==screens[i]["target"]
                    row[arm]["fields"] = event
        stream(path.with_name(path.stem+"_marks.txt"),rows,export)
    return 2*N*len(SETS)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--compare",action="store_true")
    args = ap.parse_args()
    materials = [load_json(WORK/f"{key}.json") for key in ("practice","panels")] if (
                 args.export or args.compare) else None
    counts = [(*drawing(s,materials,args.export),tap(s,materials,args.export)) for s in (1,2,3)]
    print("Drawing inputs, of which individual diagnostics, typing inputs",counts,np.sum(counts,axis=0))
