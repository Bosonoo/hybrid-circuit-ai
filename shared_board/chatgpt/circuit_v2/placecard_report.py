"""PLACECARD. Histories and snapshots stay outside Git. Export counts and fingerprints."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from placecard_mask import gather, rows, pin, setup, ARMS, deck, BITS
from placecard_marks import RATINGS
from placecard_fit import read, folder
from placecard_cases import TRAIN
import re
from pilothouse_report import utterance, ask
from report import output
import placecard_counts as public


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
            for k, ((role, prompt), z, pulse) in enumerate(zip(x["turns"], v["history"], v["signals"], strict=True)):
                target = x["endpoint"] if role in ("route","pick") else x["location"] if role == "place" else ""
                strict, loose = ask(target, z)
                gap = v["checks"][0]["gap"] if role == "route" else []
                detail = utterance(z)
                assert detail["request"] == pin(prompt)
                # Neither string nor label is available during generation.
                match = bool(target and re.search(r"(?<![a-z])"+re.escape(target.lower())+r"(?![a-z])",
                                                  z["reply"]["text"].lower()))
                contact = dict(calls=pulse["calls"], vote=pulse["vote"], focus=pulse["focus"],
                               lead=pulse["gap"], focus_gap=pulse["distance"], currents=pulse["signals"],
                               contains=int(match))
                group.append(dict(**tag, k=k, role=role, **detail, target=pin(target), exact=strict, short=loose,
                                  distance=x.get("depth",0), before_story=x.get("first",0), flip=x["invert"],
                                  seen=pin(None if a=='joint' else pulse), **contact, command=pin(z["prob"]), margin=round(1.e6*(z["prob"][0]-z["prob"][1])),
                                  internal=int(bool(gap) and min(gap)>1.e-6),
                                  width=len(gap), margins=pin(gap), gap=round(min(gap)*1.e6) if gap else 0))
            records.append(dict(**tag, study=pin(x), logs=pin(group), signature=lab, rank=pos, digest=stamp,
                                actor=cfg["models"][a]["actor"], reader=cfg["models"][a]["weight"],
                                ms=test, again=replay, state=v["snapshot"], **dict(zip(BITS,map(int,answers),strict=True))))
            lines.extend(group)
    parent = cfg["origin"]
    model = dict(seed=i, package=parent["package"], n=parent["count"], config=pin(cfg),
                 deck=parent["design"], actor=parent["actor"], projection=parent["net"],
                 source=cfg["parent"], code=cfg["script"], order=parent["order"],
                 new=len(scores), cards=digest, scores=pin(scores), records=pin(records), lines=pin(lines))
    fits, steps = [], []
    for a in TRAIN:
        d = folder(h,i,a)
        pre,data = [read(d/(phase+".json")) for phase in ("pre","fit")]
        study = data["cfg"]
        spec = cfg["models"][a]
        assert spec["fit"] == pin(data) and study["origin"] == parent
        assert pre["log"] == data["log"][:110]
        block = [dict(seed=i,arm=a,**r,weight=r.get("weights","none"),opt=r.get("optimizer","none"))
                 for r in data["log"]]
        for r in block:
            r.pop("weights",None)
            r.pop("optimizer",None)
        fits.append(dict(seed=i,arm=a,training=pin(study),inputs=study["practice"],
                       parent=study["initial"],actual=spec["actor"],reader=spec["weight"],
                       n=study["examples"],rate=round(1.e6*study["rate"]),clip=study["clip"],
                       ten=data["replay"],log=pin(block),first=pre["mark"]["file"],last=data["mark"]["file"],
                       first_hash=pre["mark"]["hash"],last_hash=data["mark"]["hash"],
                       start_ms=round(1000*pre["seconds"]),end_ms=round(1000*data["seconds"])))
        steps.extend(block)
    return dict(models=[model], fits=fits, steps=steps, records=records, lines=lines)


def report(h):
    data = {k:[] for k in public.RAW}
    for i in (1,2,3):
        if (h / "v2placecard29" / str(i) / "cards.jsonl").is_file():
            for name, block in export(h,i).items(): data[name].extend(block)
    assert data["models"]
    data.update(public.total(**data))
    for name, block in data.items():
        for j in range(0, len(block), 640):
            output(f"placecard_{name}_{j//640+1:03d}.csv", block[j:j+640])
        seen = list(rows(name,"placecard"))
        assert seen == block, (name,len(seen),len(block),next(((j,k)for j,(a,b)in
                enumerate(zip(seen,block))for k in b if a.get(k)!=b[k]),None))
    public.verify()


if __name__ == "__main__":
    setup()
    report(Path(sys.argv[1]))
