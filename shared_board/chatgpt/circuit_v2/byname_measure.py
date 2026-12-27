"""BYNAME. Frozen contact test plus separate examiner-only retrieval check."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byname_fit as fit
import byname_cell as cell
import threader2_fit as earlier
import treadle_fit as keyboard
from byname_fit import c,lab,sha,pin,torch,ADDR,fingerprint,read,save,guard
from byname_cases import PANELS,STEPS_TO_ASK,CHECK,WAYS
from loom_counts import rows
from report import output


def scripts():
    return {**fit.files(),**earlier.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
        ("treadle_fit","treadle_cache","byname_measure","byname_cell","bookcloth_cell","latchkey_cell")}}


def parent(home,i):
    layer,surface=fit.load_base(home,i)
    gate,snapshot=earlier.load(home,i,"rc")
    hand,trace=keyboard.load(home,i,"carry")
    d=home/"v2playhouse28"/("linked"+str(i))
    article,=[r for r in rows("writers","playhouse")if r["arm"]=="linked"and r["seed"]==i]
    assert d==d.resolve()and sha(d/"fit.json")==article["fit"]
    record=read(d/"fit.json")
    cfg=record["cfg"]
    assert pin(cfg)==article["config"]and cfg["original"]==article["base"]
    assert record["mark"]["file"]==article["last"]and cfg["i"]==i
    native,focus,treadle=[fingerprint(u.state_dict())for u in (layer,gate,hand)]
    assert cfg["anchor"]==pin([cfg["fixed"],native,focus,treadle])
    assert snapshot["cfg"]["view"]==fingerprint(surface.body)
    assert torch.equal(surface.book,layer.spelling)
    return layer,gate,surface,dict(seed=i,net=article["model"],source=article["fit"],
        base=native,topic=focus,view=fingerprint(surface.body),held=cfg["anchor"])


def order(iterable,rev):return tuple(iterable)[::-1]if rev else iterable


def series(floor,gate,s,panel):
    deck=[c.setup(panel,j)for j in range(48)]
    n=deck[0]["first"]
    memory=floor.initial(len(deck))
    subject=cell.empty(memory)
    steps=[]
    roots=[]
    for k in range(len(deck[0]["lines"])):
        seen=s.lines([v["lines"][k]for v in deck])
        core,detail=cell.contact(floor,gate,memory,seen,subject,way="base",check=True)
        after,(signal,mode),(_,_,query),kept,prime,marks,gain=core
        roots.append(fingerprint([memory,subject,after,kept,prime,gain]))
        if n<=k<n+3:
            steps.append((memory,query,signal,detail,marks))
        memory,subject=after,kept
    assert len(steps)==3
    return deck,steps,roots


def readout(signals,book):
    scores=signals@book.t()
    z=scores.topk(2,dim=-1)
    return torch.where(z.values[:,:,0]>z.values[:,:,1],z.indices[:,:,0],-1).tolist()


def same(seq,word,s):
    wanted=[*s.ids(word),3]
    assert 1<len(wanted)<=5
    return int(seq[:len(wanted)]==wanted)


def evaluate(s,floor,panel,index,donor,rev):
    deck,steps,roots=index
    result={}
    for step in order(range(3),rev):
        memory,q,base,detail,(p,y,rate)=steps[step]
        # Use a privileged key only AFTER the unassisted state sequence is fixed.
        expected=lab.code(s,[[r["label"]]for r in deck])[:,0,:ADDR]/8.
        agree=(expected*q).sum(-1)
        ideal=cell.read(memory,expected)
        iv=readout(ideal[:,:,ADDR:].reshape(len(q),4*cell.m.COUNT,cell.m.BITS),floor.spelling)
        length,_=cell.amount(ideal)
        for way in order(WAYS,rev):
            borrow=donor[1][step][3]["count"]if way=="offset"else None
            out,shift,depth,strength=cell.project(base,detail["raw"],way,borrow)
            if way=="base":assert torch.equal(out,base)
            observed=readout(out,floor.spelling)
            for j,task in enumerate(deck):
                n=task["depth"]
                def peek(k):
                    return same(iv[j][cell.m.COUNT*k:],task["relation"][k],s)
                def picked(k,w):
                    return same(observed[j][cell.WIDTH*k:],w,s)
                def contact(trip):return tuple(picked(k,w)for k,w in enumerate(trip))
                # Unknown trials have no desired content. Detect a false match to either known story.
                own=contact(task["roles"][0])
                rival=contact(task["roles"][1])
                slot=task["first"]+step
                result[way,j,step]=dict(way=way,panel=panel,j=j,word=STEPS_TO_ASK[step],task=pin(task),
                    source=roots[slot],alignment=round(1.e6*float(agree[j])),point=int(agree[j]>=.90),
                    site=int(y[j].argmax()),intent=int(p[j].argmax()),force=round(1.e6*float(rate[j,0])),
                    depth=int(depth[j]),shift=int(shift[j]),oracle_depth=int(length[j]),
                    **{"v"+str(k+1):round(1.e6*float(strength[j,k]))for k in range(4)},
                    first=peek(0)if n else 0,written=int(bool(n)and all(peek(k)for k in range(n))),
                    item=own[0]if n else 0,person=own[1]if n else 0,place=own[2]if n else 0,
                    all_facts=int(bool(n)and all(own)),other=int(bool(n)and all(rival)),
                    familiar=int(all(own)or all(rival)),spelling=pin(observed[j]))
    return [result[way,j,k]for way in WAYS for j in range(48)for k in range(3)]


@torch.no_grad()
def evaluate_all(home,i,phase):
    begin=time.monotonic()
    guard(home,begin)
    base,gate,s,meta=parent(home,i)
    rev=phase=="repeat"
    for arm in order(CHECK,rev):
        start=time.monotonic()
        layer=base if arm=="parent"else fit.load(home,i,arm,base)[0]
        code=fingerprint(layer.state_dict())
        samples={name:series(layer,gate,s,name)for name in order(PANELS,rev)}
        decisions={}
        for p in order(range(len(PANELS)),rev):
            here=PANELS[p]
            donor=PANELS[c.OFFSET[p]]
            decisions[here]=evaluate(s,layer,here,samples[here],samples[donor],rev)
        assert code==fingerprint(layer.state_dict())and meta["topic"]==fingerprint(gate.state_dict())
        proof=dict(info=meta,arm=arm,scripts=scripts(),model=code,lock=fit.lock(layer),deck=fit.DECK,
             states=[pin(samples[k][2])for k in PANELS],rows=[r for k in PANELS for r in decisions[k]])
        d=fit.path(home,i,arm if arm!="parent"else None)
        f=d/(phase+".json")
        if rev:assert proof==read(d/"exam.json")["proof"]
        if f.exists():assert read(f)["proof"]==proof
        else:save(f,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-start))
        guard(home,begin)
        print("BYNAME",i,arm,phase,code[:10],len(proof["rows"]),round(time.monotonic()-start,1),flush=True)


def grade(home):
    import byname_counts as score
    table={k:[]for k in ("fits","steps","runs","items")}
    for i in (1,2,3):
        original,_,_,meta=parent(home,i)
        for a in CHECK:
            if a=="parent":
                d=fit.path(home,i)
                layer=original
            else:
                d=fit.path(home,i,a)
                layer,x,y=fit.load(home,i,a,original)
                cfg=y["cfg"]
                assert cfg["text"]==pin(fit.plan(i))
                table["fits"].append(dict(seed=i,arm=a,trained=cfg["trained"],effective=cfg["trained"]-33,
                     course=cfg["text"],scale=int(cfg["scale"]),author=cfg["author"],base=cfg["floor"],
                     fixed=cfg["fixed"],replay=y["replay"],model=fingerprint(layer.state_dict()),config=pin(cfg),
                     start=x["mark"]["file"],final=y["mark"]["file"],fit=sha(d/"fit.json"),
                     pre_ms=round(1000*x["seconds"]),fit_ms=round(1000*y["seconds"])))
                for z in y["log"]:
                    table["steps"].append(dict(seed=i,arm=a,j=z["j"],n=z["n"],batch=z["batch"],
                      model=z.get("model",""),opt=z.get("optimizer",""),
                      **{name:round(z[name]*1.e7)for name in ("loss","direct","idle","drift","grad")}))
            x,y=[read(d/(s+".json"))for s in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and pin(p)==x["digest"]==y["digest"]and p["arm"]==a
            assert p["info"]==meta and p["scripts"]==scripts()and p["deck"]==fit.DECK
            assert p["model"]==fingerprint(layer.state_dict())and p["lock"]==fit.lock(original)
            table["runs"].append(dict(**meta,arm=a,exam=x["digest"],repeat=sha(d/"repeat.json"),
                     model=p["model"],fixed=p["lock"],code=pin(p["scripts"]),deck=p["deck"],
                     items=pin(p["rows"]),states=pin(p["states"]),exam_ms=round(1000*x["seconds"]),
                     repeat_ms=round(1000*y["seconds"])))
            table["items"].extend(dict(seed=i,arm=a,**q)for q in p["rows"])
    table.update(score.totals(table))
    for k,seq in table.items():
        for j in range(0,len(seq),432):output(f"byname_{k}_{j//432+1:03d}.csv",seq[j:j+432])
    score.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":grade(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for i in sys.argv[3:]:evaluate_all(home,int(i),sys.argv[2])
