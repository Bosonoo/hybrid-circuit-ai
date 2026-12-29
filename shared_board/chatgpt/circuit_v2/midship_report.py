"""MIDSHIP. Histories and snapshots stay outside Git. Export counts and fingerprints."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from midship_mask import gather, rows, pin, setup, ARMS, deck, BITS
from midship_marks import RATINGS
from pilothouse_report import utterance, ask
from report import output
import midship_opening as opening
import midship_counts as public


def export(h, i):
    cfg, batch, labels, old, ranks, digest = gather(h, i)
    scores = []
    if ranks:
        source, values = RATINGS[i]
        assert source == digest
        scores = values.split()
        assert len(scores) == len(ranks) and all(len(v)==5 and set(v)<={"0","1"} for v in scores)
    records = []
    lines = []
    for a in ARMS:
        for n,x in enumerate(deck(i)):
            lab = labels[a,n]
            pos = ranks.get(lab, 0)
            answers = "00000" if lab == "none" else scores[pos-1] if pos else old[lab]
            tag = dict(seed=i,arm=a,n=n,j=x["j"],scene=x["scene"])
            v, stamp, test, replay = batch[a,n]
            group = []
            for k, ((role, prompt), z, pulse) in enumerate(zip(x["turns"], v["history"], v["contacts"], strict=True)):
                target = x["endpoint"] if role in ("route","pick") else x["location"] if role == "place" else ""
                strict, loose = ask(target, z)
                gap = v["checks"][0]["gap"] if role == "route" else []
                detail = utterance(z)
                assert detail["request"] == pin(prompt)
                assert (pulse is None) == (a in ("joint","body"))
                if pulse:
                    assert 1<=pulse["words"]<=52
                group.append(dict(**tag, k=k, role=role, **detail, target=pin(target), exact=strict, short=loose,
                                  distance=x.get("depth",0), before_story=x.get("first",0), flip=x["invert"],
                                  seen=pin(pulse), command=pin(z["prob"]), margin=round(1.e6*(z["prob"][0]-z["prob"][1])),
                                  internal=int(bool(gap) and min(gap)>1.e-6),
                                  width=len(gap), margins=pin(gap), gap=round(min(gap)*1.e6) if gap else 0))
            records.append(dict(**tag, study=pin(x), logs=pin(group), signature=lab, rank=pos, digest=stamp,
                                actor=v["active"], reader=v["reader"],
                                ms=test, again=replay, state=v["snapshot"], **dict(zip(BITS,map(int,answers),strict=True))))
            lines.extend(group)
    model = dict(seed=i, package=cfg["source"], n=cfg["count"], config=pin(cfg), deck=cfg["design"], parent=cfg["base"],
                 actor=cfg["author"], projection=cfg["projection"], midpoint=cfg["training"],
                 new=len(scores), cards=digest, scores=pin(scores), records=pin(records), lines=pin(lines))
    return dict(models=[model], records=records, lines=lines)


def control_scores(h,i,data):
    """Regrade the original PROSCENIUM traces independently, sharing only matched card marks."""
    assert i in (2,3)
    originals=opening.controls(h,i)
    joint=[v for v in data["records"] if v["arm"]=="joint"]
    for j,n in enumerate(public.CONTROL):
        a,b=originals[n]
        doc=a["proof"]
        prior=doc["value"]
        x=deck(i)[j]
        assert x["key"] and prior["facts"]==pin(x)
        tag=dict(seed=i,arm="joint",n=n,scene=x["scene"],j=x["j"])
        group=[]
        for k,((role,text),entry) in enumerate(zip(x["turns"],prior["history"],strict=True)):
            target=x["endpoint"] if role=="route" else x["location"] if role=="place" else ""
            strict,short=ask(target,entry)
            gap=prior["checks"][0]["gap"]if role=="route"else []
            group.append(dict(**tag,k=k,role=role,**utterance(entry),target=pin(target),exact=strict,short=short,
                              internal=int(bool(gap)and min(gap)>1.e-6),width=len(gap),
                              before_story=x["first"],flip=x["invert"]))
        direct=[v for v in data["lines"] if v["arm"]=="joint" and v["n"]==j]
        assert all(all(row[key]==val for key,val in g.items() if key!="n")
                   for row,g in zip(direct,group,strict=True))
        summary=dict(joint[j])
        summary.update(n=n,logs=pin(group))
        score=public.event(dict(seed=i,arm="joint"),x,summary,group)
        yield dict(**score,package=doc["package"],actor=doc["actor"],origin=pin(doc["origin"]),
                   study=prior["facts"],history=pin((prior["history"],prior["checks"])),reference=a["digest"],
                   repeat=b["digest"],ms=round(a["seconds"]*1000),again=round(b["seconds"]*1000),
                   card=joint[j]["signature"],replay=joint[j]["digest"])


def report(h):
    data = {k:[] for k in public.RAW}
    anchors=[]
    for i in (1,2,3):
        if (h / "v2midship29" / str(i) / "cards.jsonl").is_file():
            with opening.use(i): shard=export(h,i)
            if i!=1:anchors.extend(control_scores(h,i,shard))
            for name, block in shard.items(): data[name].extend(block)
    assert data["models"]
    data.update(public.total(**data,anchors=anchors))
    if anchors:data["anchors"]=anchors
    for name, block in data.items():
        for j in range(0, len(block), 640):
            output(f"midship_{name}_{j//640+1:03d}.csv", block[j:j+640])
        assert list(rows(name,"midship")) == block
    public.verify()


if __name__ == "__main__":
    setup()
    report(Path(sys.argv[1]))
