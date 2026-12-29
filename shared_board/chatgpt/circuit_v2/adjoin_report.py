"""ADJOIN. Verify the in-context decisions and export numeric evidence without transcripts."""
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import adjoin_counts as public
from adjoin_counts import rows,TRAIN
from adjoin_run import (pin,training,folder,sha,setup,checked,ready,code,data,controls,
                         grouped,read,TEST,ARMS,cases)
from report import output
from pilothouse_report import utterance,ask


def export(h,i):
    d=folder(h,i)
    base=read(d/"ready.json")
    cfg=base["config"]
    root=cfg["origin"]
    parent,refs=controls(h,i,"repeat")
    assert cfg["code"]==grouped(code)and cfg["source"]==pin(parent)and cfg["refs"]==pin(refs)
    assert root["scripts"]==grouped(data.code) and root["design"]==cases.audit(i)==data.STAMPS[i-1]
    assert root["record"]==pin(parent["origin"])and cfg["seed"]==root["seed"]==i
    assert ready(d,cfg,refs)==base
    fits,steps=[],[]
    for a in TRAIN:
        start=read(folder(h,i,a)/"pre.json")
        m,fit=training.load(h,i,a,root)
        stamp=fit["cfg"]
        obs=stamp["sensor"]
        key=training.fingerprint(m.state_dict())
        assert cfg["readers"][a]==dict(command=key,proof=pin(fit))
        block=[]
        for q in fit["log"]:
            row=dict(q)
            row.update(weight=row.pop("weights","none"),opt=row.pop("optimizer","none"))
            block.append(dict(seed=i,arm=a,**row))
        fits.append(dict(seed=i,arm=a,parent=stamp["initial"],weight=key,inputs=obs["features"],
            samples=obs["source"],shared=obs["shared"],legacy=obs["lesson"],delta=obs["delta"],
            log=pin(block),recipe=pin(stamp),clip=stamp["clip"],rate=round(stamp["rate"]*1.e6),
            replay=fit["replay"],pre_ms=round(start["seconds"]*1000),fit_ms=round(fit["seconds"]*1000),
            first=fit["marks"]["100"]["file"],middle=fit["marks"]["512"]["file"],last=fit["marks"]["1024"]["file"]))
        steps.extend(block)
    records,lines=[],[]
    for a in ARMS:
        s,b=a.split("_")
        for n in TEST:
            x=cases.deck()[n]
            first,second=[checked(d,cfg,refs,a,n,p)for p in ("exam","repeat")]
            assert first["proof"]==second["proof"]
            v=first["proof"]
            assert v["checks"]==[]
            tag=dict(seed=i,arm=a,n=n,j=x["j"],scene=x["scene"])
            group = []
            for k, ((role, prompt), z, pulse) in enumerate(zip(x["turns"], v["history"], v["signals"], strict=True)):
                target = x["endpoint"] if role=="pick" else x["location"] if role == "place" else ""
                strict, loose = ask(target, z)
                detail = utterance(z)
                assert detail["request"] == pin(prompt)
                # Neither string nor label is available during generation.
                match = bool(target and re.search(r"(?<![a-z])"+re.escape(target.lower())+r"(?![a-z])",
                                                  z["reply"]["text"].lower()))
                contact = dict(calls=pulse["calls"], vote=pulse["vote"], focus=pulse["focus"],
                               lead=pulse["gap"], focus_gap=pulse["distance"], currents=pulse["signals"],
                               contains=int(match))
                group.append(dict(**tag, k=k, role=role, **detail, target=pin(target), exact=strict, short=loose,
                                  command=pin(z["prob"]), margin=round(1.e6*(z["prob"][0]-z["prob"][1])), **contact))
            records.append(dict(**tag,study=pin(x),logs=pin(group),actor=cfg["models"][a],
                 head=cfg["readers"][b]["command"],sweeps=root["readers"][s]["net"],
                 first_ms=round(first["seconds"]*1.e3),again_ms=round(second["seconds"]*1.e3),
                 digest=first["digest"],snapshot=v["snapshot"]))
            lines.extend(group)
    model=dict(seed=i,actor=root["actor"],package=root["package"],n=data.PARAMS,config=pin(cfg),
           design=root["design"],original=root["command"],route=root["route"],paired=root["paired"],
           checks=len(base["controls"]),controls=pin(base["controls"]),models=pin(cfg["models"]),
           script=pin(cfg["code"]),previous=cfg["source"],refs=cfg["refs"],
           joint=root["readers"]["joint"]["net"],form=root["readers"]["form"]["net"],
           records=pin(records),lines=pin(lines))
    return dict(models=[model],fits=fits,steps=steps,records=records,lines=lines)


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        d=h/data.ROOT/str(i)
        if not all((d/f"repeat_{a}_{n}.json").is_file()for a in ARMS for n in TEST):continue
        for k,block in export(h,i).items():table[k].extend(block)
    assert table["models"]
    table.update(public.total(**table))
    for k,block in table.items():
        for j in range(0,len(block),640):
            output(f"adjoin_{k}_{j//640+1:03d}.csv",block[j:j+640])
        assert list(rows(k,"adjoin"))==block,k
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
