"""CAUCUSR. Packed response audits without decoded words or parameters."""
import csv, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kinship_cases as z
from kinship_cases import c
import report

MODES=("native","bypass","alone","learned","clone","transpose","exchange","intent")
KEYS=("seed","arm","kind","split")
NAMES=("trained","independent","other","reversed")
COURSES=("joint","pool")


def fit_flags(rows,view):
    assert set(view)==set(MODES) and view["native"]==view["bypass"]
    assert view["learned"]==view["clone"] and all(len(v)==len(rows) for v in view.values())
    records=[]
    for j in range(0,len(rows),16):
        entry=dict(group=j//16)
        for a in MODES:
            flags=[]
            for u in range(j,j+16):
                x,y=rows[u]
                seq=c.unpack(view[a][u])
                donor=rows[u^12][1][0]
                assert donor==rows[u^2][1][0]!=y[0]
                flags.append((seq==y)+2*(seq[0]==y[0])+4*(seq[0]==donor)+8*(seq[-1]==c.END)
                         +16*(seq[0]<9 and seq[0] not in x[:4:2])+32*(len(y)==4 and seq[1:3]==y[1:3]))
            entry[a]="b"+bytes(flags).hex()
        records.append(entry)
    return records


def scores(block):
    n=len(block)*8
    assert n in (1944,1872)and [r["group"]for r in block]==list(range(n//8))
    def unpack(name):
        assert all(r[name][0]=="b" and len(r[name])==33 for r in block)
        return b"".join(bytes.fromhex(r[name][1:])for r in block)
    base=unpack("native")
    learned=unpack("learned")
    assert base==unpack("bypass")and learned==unpack("clone")
    out={}
    for mode in MODES:
        raw=unpack(mode)
        assert all(w<64 and w&22 in (0,2,4,16) and (not w&1 or w&10==10)for w in raw)
        exact=[w&1 for w in raw]
        visits=[x*y for x,y in zip(exact[::2],exact[1::2])]
        def count(fn):return sum(bool(fn(x,y,w)) for x,y,w in zip(base,learned,raw,strict=True))
        out[mode]=dict(mode=mode,n=n,person=sum(exact[::2]),scene=sum(exact[1::2]),both=sum(visits),
            groups=sum(all(visits[j:j+8])for j in range(0,n,8)),
            actor=count(lambda x,y,w:w&2),other=count(lambda x,y,w:w&4),absent=count(lambda x,y,w:w&16),
            ends=count(lambda x,y,w:w&8),tools=count(lambda x,y,w:w&32),
            repair=count(lambda x,y,w:not x&1 and w&1),spoil=count(lambda x,y,w:x&1 and not w&1),
            recipient=count(lambda x,y,w:y&2),recipient_to_other=count(lambda x,y,w:y&2 and w&4),
            other_to_recipient=count(lambda x,y,w:y&4 and w&2))
    return out


def reduce(rows):
    index={}
    for tag,r in rows:index.setdefault(tuple(tag[k]for k in KEYS),[]).append(r)
    allrows=[]
    parts={}
    for key,block in index.items():
        tag=dict(zip(KEYS,key))
        d=scores(block)
        assert d["native"]["n"]==(1872 if tag["split"]=="other"else 1944)
        parts[key]=d
        allrows.extend({**tag,**v}for v in d.values())
    marks=[]
    for i,a in sorted({t[:2]for t in index}):
        locked=increase=exchange=intent=trained=reverse=1
        for name in NAMES:
            u,p=(parts[i,a,k,name]for k in COURSES)
            before=u["native"]
            assert before==p["native"]
            test=u["learned"]
            n=test["n"]
            if name=="trained":
                trained=int(all(100*(before[v]-test[v])<=n for v in ("person","scene")))
            elif name=="reversed":
                reverse=int(5*test["both"]>=4*n)
            else:
                locked&=10*test["both"]>=9*n and 40*test["groups"]>=4*n
                increase&=100*(test["both"]-max(before["both"],p["learned"]["both"]))>=15*n
                exchange&=5*u["exchange"]["other"]>=8*n
                intent&=5*u["intent"]["other"]>=8*n
        marks.append(dict(seed=i,arm=a,joint=locked,gain=increase,practice=trained,
            exchange=exchange,intent=intent,passed=locked*increase*trained*exchange*intent,reversed=reverse))
    return dict(summary=allrows,decisions=marks)


def emit():
    import caucusr as s
    h=report.DATA
    rows=[]; fits=[]; curves=[]; gates=[]
    for i in (1,2,3):
        for arm in ("rc","gru"):
            if not all((s.location(h,i,arm,a)/"repeat.json").exists() for a in COURSES):continue
            src=s.k.site(h,i,arm,"islands")
            prior=s.read(src/"exam.json")["proof"]
            material=z.make(i)
            tr=z.flatten(sorted(set(z.chain.from_iterable(material["islands"]))))
            panels=z.panels(i,"islands",material)
            decks=dict(trained=tr,independent=panels[2],other=panels[3])
            for kind in COURSES:
                d=s.location(h,i,arm,kind)
                pre,fit,left,right=[s.read(d/(v+".json"))for v in ("pre","fit","exam","repeat")]
                sec=sum(v["seconds"]for v in (left,right,pre,fit))
                for v in left,right:del v["seconds"]
                cfg=fit["config"]
                assert left==right and cfg==left["config"]==pre["config"] and cfg["code"]==s.code()
                assert cfg["base"]==s.read(src/"step32000.json")["net"]and cfg["parent"]==c.seal(prior)
                assert cfg["stimuli"]==c.seal(decks) and left["writer"]==fit["final"]
                assert left["fit"]==s.sha(d/"fit.json")and left["pre"]==s.sha(d/"pre.json")
                assert pre["tape"]==fit["tape"] and len(pre["tape"])==10 and pre["tape"][-1]["net"]==pre["final"]
                assert fit["final"]==s.read(d/f"step{s.END}.json")["net"]and s.END==fit["curve"][-1]["step"]
                tag=dict(seed=i,arm=arm,kind=kind)
                for n in NAMES:
                    view=left["views"][n]
                    split="independent"if n=="reversed" else n
                    deck=decks[split]
                    if split==n:assert view["outputs"]["native"]==prior["cases"][n]
                    packed=fit_flags(deck,view["outputs"])
                    assert c.seal(packed)==view["flags"]
                    rows.extend((dict(**tag,split=n),v)for v in packed)
                    gates.append(dict(**tag,split=n,history=view["raw"],gain=view["mean"][0],
                                      **{f"pair{j//2}_{j%2}":v for j,v in enumerate(view["mean"][1:])}))
                curves.extend({**tag,**v}for v in fit["curve"])
                fits.append(dict(**tag,**{k:v for k,v in cfg.items()if k!="code"},
                                 code=c.seal(cfg["code"]),tape=c.seal(fit["tape"]),end=fit["final"],
                                 exam=s.sha(d/"exam.json"),repeat=s.sha(d/"repeat.json"),seconds=round(sec,4)))
    values=reduce(rows)
    assert fits
    values.update(fits=fits,gates=gates,curves=curves)
    full=[{**a,**b}for a,b in rows]
    for j in range(0,len(full),500):
        report.output(f"caucusr_pairs_{j//500+1:03d}.csv",full[j:j+500])
    for k,x in values.items():report.output(f"caucusr_{k}_001.csv",x)
    print("CAUCUSR",len(full),"groups",len(fits),"fits")


def table(name):
    folder=Path(__file__).resolve().parent/"metrics"
    out=[]
    for i,p in enumerate(sorted(folder.glob(f"caucusr_{name}_???.csv")),1):
        assert p.name==f"caucusr_{name}_{i:03d}.csv" and len(out)==500*(i-1)
        with p.open(encoding="utf-8-sig",newline="")as f:out+=list(csv.DictReader(f))
    assert out
    return out


def public():
    items=table("fits")
    assert len(items) in range(2,13,2)
    for earlier,later in zip(items[::2],items[1::2]):
        for field in "seed arm initial base training stimuli parent old new code".split():
            assert earlier[field]==later[field]
        assert earlier["kind"]=="joint" and later["kind"]=="pool" and later["new"]=="2275"
    rows=[]
    for v in table("pairs"):
        tag={k:v.pop(k)for k in KEYS}
        tag["seed"]=int(tag["seed"])
        v["group"]=int(v["group"])
        rows.append((tag,v))
    assert len(rows)==(3*243+234)*len(items)
    assert len(table("gates"))==4*len(items) and len(table("curves"))==17*len(items)
    result=reduce(rows)
    assert len(result["decisions"])==len(items)//2
    for k,s in result.items():assert [{a:str(b)for a,b in v.items()}for v in s]==table(k)
    for r in result["decisions"]:print(*r.values())
    print("CAUCUSR paired scores independently verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["emit"]:emit()
    elif sys.argv[1:]==["test"]:public()
    else:raise ValueError(sys.argv[1:])
