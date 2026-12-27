"""TINKER. Hold out the actual tool for every problem. One frozen writer throughout.
python -I -B tinker_read.py INPUTS TRIALS exam 1/parent 1/fixed 1/varied
Use 'repeat' in a fresh process to reverse the matched visits.
"""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tinker_train as m
from tinker_train import k,d,c
import briar_read as r
from briar_read import w,torch,s,g,blue,guard,Clock,Tokenizer,prev,split


def code():
    return dict(r.stamp(),**{n:w.digest(Path(__file__).with_name(n+".py"))
                for n in ("tinker_world","tinker_cases","tinker_train","tinker_deck","tinker_read")})


def source(home,i,arm):
    assert i in (1,2,3) and arm in (*c.ARMS,"parent")
    ref=dict(seed=i,split=arm,begin=w.PARENTS[i-1],n=0,whole=w.PARENTS[i-1])
    net=prev.model.create(home/f"v2seafoldcourse{i}",i,"open")
    if arm!="parent":
        p=m.target(home,i,arm)
        f=w.read(p/"fit.json")
        assert f["spec"]==m.plan(i,arm,f["spec"]["deck"])
        assert f["end"]==k.N and f["start"]==m.CUT and f["restored"]==10
        assert f["history"][:110]==w.read(p/"pre.json")["history"]
        ref.update(n=k.N,whole=f["combined"],file=w.digest(p/"fit.json"))
        w.load_flat(p/"writer.f32",net,w.AMOUNT,ref["whole"])
    assert w.flat(net)==ref["whole"]
    net.requires_grad_(False).eval()
    blue.fast.enable(False)
    return net,ref



def cards(mode,z,ids):
    def short(q):return [0,1,*ids(q),3,2]
    deck=c.panel(mode,z)
    questions=[[short(q["story"][0])for q in deck],[short(q["extra"])for q in deck]]
    main=r.render(deck,ids,False)
    # Remove all grading metadata and both short answers. Neither visit
    # receives a prior question, answer or another inspection of the facts.
    stripped=[{mode:["dummy",*v[mode][1:]] for mode in ("story","discuss")}for v in deck]
    assert r.render(stripped,ids,False)==main and main[0] is None
    return main,questions


def recount(mode,z,record,seen,tok,legal):
    deck=c.panel(mode,z)
    shots=record["brief"]
    names,objects=[list(s.decode(t,tok,legal,12))for t in shots]
    tape=record["long"]
    assert tape["first"]is None
    def decoded(which):
        return list(zip(*(s.decode(source,tok,legal,s.c.CAP if j==0 and which=="story"else 12)
                    for j,source in enumerate(tape[which])),strict=True))
    result=[]
    writing=decoded("story")
    quiet=decoded("discuss")
    assert len(writing)==len(quiet)==len(names)==len(objects)==12
    for j,(card,request,answers,stop) in enumerate(zip(deck,seen[0][1]["story"][0],
                                                    writing,quiet,strict=True)):
        original,kid,_=g.assess(card,None,answers,stop,len(request),tok)
        assert original["asked"]==0 and card["swap"]==z and card["j"]==j
        words=s.score.c.words(answers[0]["text"])
        lines=s.score.grade.sentences(answers[0]["text"])
        actors=g.action(card,lines)
        other=dict(card,tool=card["bad"],bad=card["tool"])
        broken=g.action(other,lines)
        # Retain the original action measure, but a story that also says
        # the other person solved it or someone used the broken tool cannot
        # count as specifically identifying the physical solution.
        clean=int(original["exclusive"]and not broken)
        exact=int(clean and any(who==1 and cause and card["skill"] in lines[line].split()
                   for line,_,who,cause in actors))
        former=c.u.scene(card["task"],0,2)[1]
        fields=("words","form","ended","unsolicited","quiet","tool","right","wrong","cause","active",
                "named","calc","final","final2","both","grounded","exclusive","fingerprint","tape")
        row=dict(mode=mode,z=z,j=j,**{k0:original[k0]for k0 in fields},
                 worker=int(s.exact(names[j],card["worker"])),item=int(s.exact(objects[j],card["tool"])),
                 rival=int(s.exact(objects[j],card["bad"])),
                 former=int(s.exact(objects[j],former)),former_in_text=int(former in words),
                 broken=int(bool(broken)),clean=clean,specific=exact,
                 complete=clean*original["both"],identity=w.stamp(kid),
                 short=w.stamp([names[j],objects[j]]))
        result.append(row)
    return result


def additional(home,model,i,folder,mask,tok,ids,again):
    clock=Clock(model,"cuda")
    draws=torch.from_numpy(s.c.noise())
    tests=[(name,z)for name in c.PANELS for z in range(2)]
    stored={}
    for name,z in (reversed(tests)if again else tests):
        guard(home)
        seen=cards(name,z,ids)
        data={"brief":[None,None]}
        for key in ((2,1,0)if again else (0,1,2)):
            if key==2:
                data["long"]=r.tell(clock,mask,draws,seen[0],again,home)
            else:
                shot,_=s.answer(clock,mask,seen[1][key],None)
                data["brief"][key]=shot
        fields=recount(name,z,data,seen,tok,mask)
        path=folder/(name+str(z)+"_extra.json")
        mark=r.store(path,data,again)
        stored[name+str(z)]=dict(raw=mark,inputs=w.stamp(seen),rows=fields)
    return dict(samples=stored,ticks=clock.ticks,proof=clock.proof,noise=s.RANDOM)


@torch.no_grad()
def run(home,i,arm,phase):
    assert phase in ("exam","repeat")and arm in (*c.ARMS,"parent")
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)
    folder=home/f"v2tinker_eval{i}"/arm
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    guard(home)
    path=folder/(phase+".json")
    if path.is_file():
        assert w.read(path)["proof"]["new_code"]==code()
        if phase=="repeat":assert w.read(path)["proof"]==w.read(folder/"exam.json")["proof"]
        return
    assert c.audit()==d.EXAM
    net,ref=source(home,i,arm)
    assert not any(v.requires_grad for v in net.parameters())
    before=w.flat(net)
    again=phase=="repeat"
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=blue.b.encoder(home)
    mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
    first=guard(home)
    torch.cuda.reset_peak_memory_stats()
    def more():
        return additional(home,net,i,folder,mask,tok,ids,again)
    if again:
        added=more()
        gc.collect()
        torch.cuda.empty_cache()
    out=r.read(home,net,ref,folder,phase)
    if not again:added=more()
    assert added["proof"]==out["clock"]and ref["whole"]==w.flat(net)==before
    out.update(new_code=code(),extended=added,exam=d.EXAM)
    if again:assert out==w.read(folder/"exam.json")["proof"]
    seconds=time.monotonic()-start
    high=torch.cuda.max_memory_allocated()
    assert high<=k.LIMIT and seconds<7200
    r.note(path,dict(proof=out,seconds=seconds,peak=high,heat=[first,guard(home)]))
    q=[v for n,t in added["samples"].items()if not n.startswith("fam") for v in t["rows"]]
    print("TINKER",i,arm,phase,"of 48",*[sum(v[h]for v in q)for h in
          ("worker","item","form","clean","specific","complete")],
          "earlier",out["ordinary"]["complete"],flush=True)


if __name__=="__main__":
    home=split(*map(Path,sys.argv[1:3]))
    for item in sys.argv[4:]:
        i,name=item.split("/")
        run(home,int(i),name,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
