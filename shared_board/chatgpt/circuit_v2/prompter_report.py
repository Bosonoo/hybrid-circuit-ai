"""PROMPTER. Preserve all exposure, order, safety and contrasting contact receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prompter_run import train,read,sha,pin,place,code,DECK,ARMS,EXTRA,sources,fingerprint,cue
from prompter_counts import MODES,RAW,total,verify,rows,AXES,CROSS
from report import output


def export(h,i):
    d=place(h,i)
    x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
    z=x["proof"]
    assert z==y["proof"]and x["stamp"]==pin(z)==y["stamp"]
    cfg=z["cfg"]
    assert cfg["seed"]==i and cfg["deck"]==DECK and cfg["code"]==code()
    ref,diagnostic=sources(h,i)
    assert cfg['contrast']==pin(diagnostic) and cfg['model']['original']==ref['cfg']['model']['balanced']
    assert cfg["extra"]==EXTRA and cfg["prior"]==pin(ref)
    assert cfg["base"]==ref["cfg"]["base"]and cfg["model"]["direct"]==ref["cfg"]["model"]["direct"]
    assert cfg["engine"]==str(train.torch.__version__)
    result={k:[]for k in RAW[1:]}
    for a in ARMS:
        net,r=train.load(h,i,a)
        c=r["cfg"]
        root=place(h,i,a)
        first=read(root/"pre.json")
        final=fingerprint(net.state_dict())
        assert cfg["base"]==c["author"]and cfg["model"][a]==final
        assert first["cfg"]==c and len(r["rows"])==train.STEPS
        tag=dict(seed=i,arm=a)
        result["fits"].append(dict(**tag,n=c["n"],removed=c["added"],material=c["material"],initial=c["initial"],
                 first=c["start"],base=c["base"],old=c["old"],final=final,cfg=pin(c),practice=c["practice"],
                 order=c["order"],pieces=c["pieces"],
                 replay=r["replay"],before=first["mark"]["file"],file=r["mark"]["file"],
                 pre_ms=round(first["seconds"]*1000),fit_ms=round(r["seconds"]*1000)))
        for q in r["rows"]:
            result["steps"].append(dict(**tag,**dict(dict(model="none",optimizer="none",writer="none"),**q)))
    for u in z["blocks"]:
        name=dict(seed=i,panel=u["panel"],links=u["depth"],setting=u["place"])
        result["blocks"].append(dict(**name,history=pin(u["inputs"]),anchor=u["anchor"],
                      responses=u["responses"],final=pin(u["ending"])))
        assert set(u["data"])==set(MODES)
        for m in MODES:
            for item in u["data"][m]:
                ident=dict(seed=i,panel=u["panel"],length=u["depth"],setting=u["place"],mode=m,j=item["j"])
                rec={k:item[k]for k in ("link","case","memory","observation","missing","seen")}
                result["items"].append(dict(**ident,**rec,**item["scores"],
                    commands="c"+"".join(str(x)for x in item["actions"])))
                for k,q in enumerate(item["checks"]):
                    result["queries"].append(dict(**ident,slot=k,command=item["actions"][k],**q))
    for book in z["stories"]:
        assert set(book["rows"])==set(MODES)
        state={k:book[k]for k in ("anchor","cue","response","end","activity")}
        state["finish"]=state.pop("end")
        for m in MODES:
            for j,v in enumerate(book["rows"][m]):
                result["turns"].append(dict(seed=i,panel=book["panel"],mode=m,j=j,**state,**v))
    for group in z["conflict"]:
        context={k:group[k]for k in ("family","early","halt","original","inputs","middle","finish","choices")}
        assert set(group["observed"])==set(MODES)
        for m in MODES:
            for r in group["observed"][m]:
                result["opposed"].append(dict(seed=i,mode=m,**context,**r))
    tasks=cue.manifest(i)
    assert diagnostic["cfg"]["deck"]==pin(tasks)
    records=[]
    for g in CROSS:
        for item,pack in zip(tasks[g],z["commands"][g],strict=True):
            assert len(pack)==4 and all(len(q)==len(MODES)for q in pack)
            for n,a in enumerate(MODES):
                block=dict(seed=i,scenario=g,arm=a,**item)
                for tag,v in zip(AXES,pack,strict=True):
                    block.update({tag+"_"+name:value for name,value in zip(("decision","gap","lead"),v[n],strict=True)})
                records.append(block)
    result["commands"]=records
    result["runs"]=[dict(seed=i,engine=cfg["engine"],deck=DECK,extra=EXTRA,prior=cfg["prior"],
                   contrast=cfg["contrast"],words=pin(tasks),code=pin(code()),base=pin(cfg["base"]),
                   exam=x["stamp"],repeat=sha(d/"repeat.json"),exam_ms=round(1000*x["seconds"]),
                   repeat_ms=round(1000*y["seconds"]),**{k:pin(g)for k,g in result.items()})]
    return result


def report(h):
    train.setup()
    t={k:[]for k in RAW}
    for i in (1,2,3):
        if not (h/train.ROOT/str(i)/"repeat.json").is_file():continue
        for k,v in export(h,i).items():t[k].extend(v)
    t.update(total(t))
    for k,values in t.items():
        for j in range(0,len(values),1024):output(f"prompter_{k}_{j//1024+1:03d}.csv",values[j:j+1024])
        assert list(rows(k,"prompter"))==values,k
    verify()


if __name__=="__main__":report(Path(sys.argv[1]))
