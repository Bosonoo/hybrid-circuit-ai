"""Recompute SCENECHECK public tables from completed independent exams."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scenecheck_read as r
from scenecheck_read import w, torch, blue, Tokenizer, split, c, matrix
from test_scenecheck_public import summarize
import report


def verify(home,i,a,tok,mask,cards,t):
    root=home/f"v2scenecheck{i}"/a
    if not (root/"repeat.json").exists():return
    first,second=[w.read(root/f"{v}.json")for v in ("exam","repeat")]
    entry=first["proof"]
    assert entry==second["proof"]and entry["scripts"]==r.code()
    assert entry["inputs"]==matrix(cards) and entry["mask"]==w.stamp(mask.tolist())
    before=home/f"v2briar_eval{i}"/a
    original=w.read(before/"exam.json")["proof"]
    assert original==w.read(before/"repeat.json")["proof"] and w.stamp(original)==entry["original"]
    assert entry["ref"]==original["ref"] and entry["study"]==r.FIXED and entry["ref"]["seed"]==i
    assert entry["ref"]["split"]==a
    raw=root/"responses.json"
    assert w.digest(raw)==entry["raw"]
    body=w.read(raw)
    assert w.stamp(body)==entry["body"]
    plain={z:{k:v for k,v in row.items()if k!="extra"}for z,row in body["writing"]["direct"].items()}
    assert plain==w.read(before/"new_voices.json")
    assert w.stamp(plain)==entry["direct"]==original["stories"]["new"]["contents"]
    results=r.compare(body,tok,mask)
    assert results==entry["results"]
    key=dict(seed=i,arm=a)
    t["runs"].append(dict(**key,source=entry["original"],whole=entry["ref"]["whole"],
                exam=w.digest(root/"exam.json"),repeat=w.digest(root/"repeat.json"),answers=entry["raw"],
                time=first["seconds"]+second["seconds"],ticks=entry["ticks"],heat=max(first["high"],second["high"]),
                code=w.stamp(entry["scripts"]),inputs=entry["inputs"],fixed=entry["study"],mask=entry["mask"]))
    for part,rows in results.items():
        t[part].extend(dict(**key,**row) for row in rows)


def emit(home):
    assert not c.check()
    t={k:[] for k in ("runs","brief","writing")}
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    cards=r.stimuli(blue.b.encoder(home))
    for i in (1,2,3):
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        for a in ("parent","short","whole","emphasis"):
            verify(home,i,a,tok,mask,cards,t)
    t.update(summarize(t))
    for k,rows in t.items():
        for f in range(0,len(rows),480):
            report.output(f"scenecheck_{k}_{f//480+1:03d}.csv",rows[f:f+480])
    for q in t["contrast"]:
        print(q["seed"],q["arm"],q["compared"],"changed",q["repair"],q["spoil"],"met",q["met"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(split(*map(Path,sys.argv[1:3])))
