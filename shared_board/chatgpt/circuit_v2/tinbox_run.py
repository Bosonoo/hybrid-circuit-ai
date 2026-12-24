"""TINBOX. Unassisted CPU language visits, saved after an interruption."""
import sys,time,re,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_train as p
from blueleaf_train import w,t,b,torch
from seafold_read import Clock,freeze,WIDTH
from seafold_verify import decode
from tokenizers import Tokenizer
import tinbox_cases as c

DECK="1d41653ae40e501509e8bbfe520730183564b3c2489268022a09f7f3a919cbf0"
BANNED=set("yes okay sure why sorry done thanks never sorry please hello none other about would could will them her she him his its ours your their name called call story tin key little animal now here there this that answer".split())
KEYWORDS=set("because since holds holding inside contains carries carrying has where with went taken goes going put brought".split())
FREED=set("opened opens unlocks unlocked unlock turned turns free freed loose out escaped escapes release released releases flew ran".split())


def directory(home,seed,arm,n):
    assert seed in (1,2,3)
    assert (arm=="parent"and n==0)or(arm in p.data.FILES and n>0)
    return home/f"v2tinbox{seed}"/f"{arm}{n}"


def codes():
    return {name:w.digest(Path(__file__).with_name(name+".py"))for name in
        ("tinbox_run","tinbox_cases","seafold_read","seafold_wire","blueleaf_train",
         "worldschool_train","seafold_verify","worldschool_balance")}


def model(home,i,a,n):
    t.checks(home)
    d=home/f"v2seafoldcourse{i}"
    m=w.prepare(d,"cpu")
    net=w.build(d,m,"cpu",False).requires_grad_(False)
    layer=w.select(net)
    assert m["seed"]==i and w.PARENTS[i-1]==m["weights"]
    fixed=w.flat(net,layer)
    orig=p.here(home,i,a)
    initial=w.read(orig.parent/"calibration.json")
    assert initial["writer"]==w.flat(net) and initial["reference"]==m["weights"]
    source=orig.parent/"calibration.json"
    loc=0
    if n:
        meta=w.read(orig/"start.json")["meta"]
        assert (meta["seed"],meta["file"],meta["parent"],meta["fixed"])==(i,a,m["weights"],fixed)
        assert meta["programs"]["blueleaf_train"]==w.digest(Path(p.__file__))
        assert meta["code"]==w.stamp(w.code())
        assert w.read(orig/"pre.json")==w.read(orig/"replayed.json")
        assert p.timeline(orig,meta)[0]["step"]>=n
        fs=[f for f in orig.glob("record[0-9]*.json")if w.read(f)["step"]==n]
        source=max(fs,key=lambda x:int(x.stem[6:]))
        data=w.read(source)
        loc=data["window"]
        path=orig/f"carry{loc}.pt"
        assert data["eval"] and w.digest(path)==data["file"]
        # Restore learned weights only. No prior live history or optimizer enters the visits.
        weights=torch.load(path,weights_only=True,map_location="cpu")
        assert (weights["spec"],weights["window"],weights["step"])==(w.stamp(meta),loc,n)
        layer.load_state_dict(weights["layer"])
        assert w.flat(net,layer)==fixed and w.flat(layer)==data["part"]
    assert w.flat(net)==w.read(source)["writer"]
    p.fast.enable(False)
    return net,w.digest(source),loc


def live(cards,ids):
    return [[[0,1,*ids(s),3,2]if k==0 else[1,*ids(s),3,2]for s in words]
            for k,words in enumerate(zip(*cards,strict=True))]


def reply(clock,words,legal,use,cap):
    scores,state=clock.advance(words,use)
    start=freeze(state)
    remaining=torch.ones(12,dtype=torch.bool)
    tape=[]
    blocked=torch.zeros(12,dtype=torch.long)
    for _ in range(cap):
        if not remaining.any():break
        assert torch.isfinite(scores).all()
        blocked+=(~legal[scores.argmax(-1)])&remaining
        chosen=scores.masked_fill(~legal,-torch.inf).argmax(-1)
        assert legal[chosen].all()
        tape.append(torch.where(remaining,chosen,-1))
        clock.x[:,0].copy_(chosen)
        next_step=clock.one()
        state=torch.where(remaining[:,None],next_step[:,WIDTH:],state)
        clock.buf.copy_(state)
        scores=next_step[:,:WIDTH].clone()
        clock.ticks+=1
        remaining&=chosen.ne(3)
    return dict(start=start,end=freeze(state),ids=torch.stack(tape,1).tolist(),bad=blocked.tolist()),state


def turns(clock,prompts,legal,use,begin,end):
    out=[]
    for j in range(begin,end):
        val,use=reply(clock,prompts[j],legal,use,c.LIMITS[j])
        out.append(val)
    return out,use


def trim(s):
    return s.strip().lower().rstrip(".?!").strip()


def words(s):
    return re.findall("[a-z]+",s.lower())


def inspect(decoded,j,k,r):
    truth=c.gold(j,k,r)
    name,reason,side,now,story,recall,past=decoded
    text=[u["text"]for u in decoded]
    C=[u["reason"]=="end"for u in decoded]
    word=trim(text[0])
    seen=set(words(c.texts(j,k,r)[0]))|BANNED
    proper=C[0]and bool(re.fullmatch("[a-z]{3,12}",word))and word not in seen
    before=truth["first"]
    rival=c.gold(j,1-k,r)["first"]
    e=set(words(text[1]))
    prior=C[1] and before in e and rival not in e
    why=prior and 4<=len(words(text[1]))<=60 and {"key",truth["tin"]}<=e and bool(KEYWORDS&e)
    def place(u,s):
        return C[u]and trim(text[u])in (s,"the "+s)
    actual=place(3,truth["last"])
    earlier=place(6,before)
    mentioned=[s for s in (before,rival)if s in e]
    agreed=len(mentioned)==1 and place(6,mentioned[0])
    v=words(text[4])
    lex=set(v)
    place_ok=truth["last"]in lex and truth["rival"]not in lex
    color=truth["tin"]in lex and truth["other"]not in lex
    cast=truth["actor"]in lex and truth["animal"]in lex
    device={"key","tin"}<=lex
    used=proper and word in lex
    finish=C[4] and 20<=len(v)<=120 and text[4].strip().rstrip('"').endswith((".","?","!"))
    verb=bool(FREED&lex)
    memory=proper and C[5] and trim(text[5])==word
    arithmetic=C[2]and trim(text[2])==truth["number"]
    written=place_ok and color and cast and device and used and finish and verb
    full=written and memory and arithmetic and why and actual and earlier
    bits=dict(name=proper,place=prior,reason=why,side=arithmetic,current=actual,original=earlier,
              consistent=agreed,only_past=earlier and not actual,both=actual and earlier,
              place_written=place_ok,tin=color,cast=cast,device=device,used=used,ending=finish,
              freed=verb,story=written,recall=memory,complete=full)
    row=dict(j=j,k=k,r=r,**{a:int(z)for a,z in bits.items()},size=len(v),
             repeat6=len(v)>=7 and int(len(set(zip(*(v[q:]for q in range(6)))))<len(v)-5)or 0)
    row["empty"]=sum(not s.strip()for s in text)
    row["caps"]=C.count(False)
    row["blocked"]=sum(z["blocked"]for z in decoded)
    return row,word if proper else"",trim(text[5])if C[5]else""


def grade(out,tok,legal):
    rows=[]
    pairs={}
    names={}
    pieces=[]
    for k in (0,1):
        tape=out[str(k)]
        for r in (0,1):
            branch=tape["lead"]+tape[str(r)]
            lines=list(zip(*(decode(u,tok,legal,n)for u,n in zip(branch,c.LIMITS,strict=True)),strict=True))
            assert len(lines)==12
            for j,z in enumerate(lines):
                item,word,said=inspect(z,j,k,r)
                if word:names.setdefault(word,len(names)+1)
                item["choice"]=names.get(word,0)
                rows.append(item)
                pairs[k,r,j]=word,said
                for h,raw in enumerate(z):
                    if r and h<3:continue
                    pieces.append(dict(k=k,j=j,r=r if h>=3 else -1,turn=h,
                         length=len(raw["ids"]),cap=int(raw["reason"]!="end"),
                         blank=int(not raw["text"].strip()),blocked=raw["blocked"]))
    for row in rows:
        k,r,j=[row[x]for x in ("k","r","j")]
        neighbor=pairs[k,r,(j+1)%12][0]
        row["neighbor"]=int(bool(neighbor)and neighbor==pairs[k,r,j][1])
    assert len(rows)==48 and len(pieces)==264
    return rows,pieces


def summary(rows):
    return dict(names=sum(r["name"]for r in rows if not r["r"]),
                choices=len({r["choice"]for r in rows}-{0}),
                reasons=sum(r["reason"]for r in rows if not r["r"]),
                sums=sum(r["side"]for r in rows if not r["r"]),
                **{k:sum(r[k]for r in rows)for k in
                   ("current","original","both","story","recall","neighbor","complete")},
                **{k+"_all":sum(all(q[k]for q in rows if q["j"]==j)for j in range(12))
                   for k in ("both","story","complete")})


@torch.no_grad()
def run(home,seed,arm,n,phase):
    assert phase in ("exam","repeat")and c.audit()==DECK
    again=phase=="repeat"
    d=directory(home,seed,arm,n)
    d.mkdir(exist_ok=True,parents=True)
    path=d/(phase+".json")
    if path.exists():
        assert w.read(path)["proof"]["code"]==codes()
        if again:assert w.read(path)["proof"]==w.read(d/"exam.json")["proof"]
        print("already saved",seed,arm,n,phase)
        return
    start=time.monotonic()
    audit=home/"v2tinbox/review.json"
    check=w.read(audit)
    assert check["fixture"]==DECK and check["questions"]==75
    assert check["code"]==codes()["tinbox_cases"]and all(u["matched"]==0 for u in check["sources"])
    net,source,loc=model(home,seed,arm,n)
    before=w.flat(net)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=b.encoder(home)
    legal=torch.tensor(w.read(home/f"v2seafoldcourse{seed}"/"queries.json")["legal"],dtype=torch.bool)
    clock=Clock(net,"cpu")
    prompts={(k,r):live([c.texts(j,k,r)for j in range(12)],ids)for r in (0,1)for k in (0,1)}
    for k in (0,1):assert prompts[k,0][:3]==prompts[k,1][:3]
    out={}
    states={}
    for k in ((1,0)if again else (0,1)):
        doc={}
        boundary=d/f"mid{k}.pt"
        if not again:
            doc["lead"],s=turns(clock,prompts[k,0],legal,None,0,3)
            assert s.shape==(12,28197)and torch.isfinite(s).all()
            if not boundary.exists():t.safe(boundary,lambda f:torch.save(s,f))
        # Hand only the saved live voltages to a fresh reader at the fourth turn.
        q=torch.load(boundary,map_location="cpu",weights_only=True)
        if again:
            assert w.read(d/"exam.json")["proof"]["states"][str(k)]==freeze(q)
        else:assert torch.equal(s,q)
        frozen=freeze(q)
        states[str(k)]=frozen
        for r in ((1,0)if again else (0,1)):
            doc[str(r)],_=turns(clock,prompts[k,r],legal,(q if again else s).clone(),3,7)
            assert freeze(q)==frozen
        if again:
            doc["lead"],fresh=turns(clock,prompts[k,0],legal,None,0,3)
            assert torch.equal(fresh,q)
        assert doc["lead"][-1]["end"]==frozen
        out[str(k)]=doc
        print("prefix",seed,arm,n,k,phase,clock.ticks,round(time.monotonic()-start,2),flush=True)
        assert shutil.disk_usage(home).free>17*2**30
    assert w.flat(net)==before
    rows,pieces=grade(out,tok,legal)
    wordsfile=d/"tapes.json"
    if not again and not wordsfile.exists():t.note(wordsfile,out)
    assert w.read(wordsfile)==out
    proof=dict(seed=seed,arm=arm,step=n,source=source,window=loc,writer=before,
               review=w.digest(audit),fixture=DECK,code=codes(),states=states,
               answers=w.digest(wordsfile),order=w.stamp(out),version=str(torch.__version__),
               summaries=summary(rows),items=rows,parts=pieces,ticks=clock.ticks)
    if again:assert proof==w.read(d/"exam.json")["proof"]
    t.note(path,dict(proof=proof,seconds=time.monotonic()-start))
    print(seed,arm,n,phase,proof["summaries"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5])
