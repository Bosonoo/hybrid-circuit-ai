"""HOMEPORT. No text, numerical state or image samples are exported."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeport_run as lab
from storymark_scores import (H,report,w,Tokenizer,prefix,performance,hashed,grade,code,ok)
from test_homeport_public import group
import incharacter_cases as facts
from incharacter_cases import name
from broadsheet_scores import occurrences


def ports(t,i):
    p=lab.site(Path(),i)
    rec=report.read(p/"port.json")
    for a,info in rec["index"].items():
        assert info["seed"]==i and info["files"]==lab.system.scripts()
        assert info["policy"]==w.digest(H/p/(a+".zip"))
        assert info["arm"]==a and info["role_state"]==49
        assert info["parts"]["role.f32"]==info["authors"][a]["returning"]
        entry=info["earlier"]
        src=lab.sc.author.site(Path(),i,"rc")
        assert report.read(src/"assembled.json")==entry
        assert w.digest(H/src/"sealed.zip")==entry["policy"]
        body=report.read(src/"write.json")["proof"]
        assert body==report.read(src/"rewrite.json")["proof"] and w.stamp(body)==info["first"]
        root=lab.system.revised.original.root(Path(),i,a)
        train=report.read(root/"fit.json")
        assert hashed(root/"fit.json")==info["authors"][a]["fit"]
        assert info["parts"]["role.f32"]==train["proof"]["trained"]
        t["ports"].append(dict(seed=i,kind=a,receipt=hashed(p/"port.json"),policy=info["policy"],
             body=entry["policy"],parent=info["parent"],fit=info["authors"][a]["fit"],
             decoder=entry["parts"]["gate.f32"],hand=entry["parts"]["paper.f32"],
             compass=info["parts"]["compass.f32"],roles=info["parts"]["role.f32"],
             extra=info["role_state"],bytes=info["bytes"],added=info["authors"][a]["count"],
             attention=info["navigation"],**rec["tests"]))
    return rec


def measure(t,tag,piece,asked,target,stack,head,ui,control):
    q=piece
    art=q["ink"]
    points=set(map(tuple,art["image"]))
    assert len(points)==art["marks"]and code(sorted(points))==art["points"]
    assert q["target"]==w.stamp(asked)
    assert q["state"]>=0 and 0<=q["fraction"]<=1.000001
    checks=[grade(points,k,ui)for k in range(12)]
    assert checks==art["grades"]and [ok({**s,**art})for s in checks]==art["right"]
    scroll=q["flips"]
    active=offset=miss=0
    used=-1
    for j,v in enumerate(q["records"]):
        assert v["before"]==j and v["stamp"]==j%2
        if j:
            at,key,book,index=scroll[j-1]
            assert key in (52,53)
            if key==52:offset+=176
            else:
                active+=1
                offset=0
            assert active==book and offset==index
        part=stack[active][offset:offset+224]
        assert w.stamp(part)==v["content"] and len(part)==v["len"]
        assert v["source"]==max(range(5),key=v["level"].__getitem__)
        assert v["exact"]==int(v["observed"]==v["content"])
        miss+=int(v["source"]in (1,2)and v["mode"]!=2)
        if v["mode"]==2:
            level=v["echo"]if v["source"]==1 else v["view"]
            used=max(range(13),key=level.__getitem__)
        t["reads"].append(dict(**tag,j=j,tick=v["tick"],book=active,offset=offset,chosen=used,
             chars=v["len"],exact=v["exact"],content=v["content"],reading=v["observed"],route=v["source"],
             available=sum(v["visible"]),state=v["tag"],trace=w.stamp(v)))
    valid=int(q["visible"]and q["edge"]==q["accepted"]==1 and
        not any(q[k]for k in ("held","fields","typed","missing","submitted","issue","blocked"))and
        art["opened"]and q["attempts"]==q["applied"]==art["presses"]+1+len(scroll)and
        q["reason"]=="ink"and not miss)
    assert sum(x[1]==1 for x in q["steps"])==q["attempts"]
    chosen=head["subject"]
    desired=head["requested"]
    if control:assert control==q["actions"]
    t["turns"].append(dict(**tag,**{k:q[k]for k in ("mode","final","elapsed","active","attempts",
        "applied","submitted","visible","accepted","edge","issue","held","actions","typed","missing",
        "fields","blocked","full","pulse","fraction","signal","state","target","heard","known")},
        **{k:art[k]for k in ("marks","points","opened","cut","released","late")},
        delivered=w.stamp(q["sent"]),issued=w.stamp(q["issued"]),outcome=q["result"],
        result=q["reason"],voltage=w.stamp(q["decision"]),closing=q["heldsearch"],selected=used,
        speech=sum(int(x!=3)for x in q["issued"]),mask=sum(int(z)<<i for i,z in enumerate(art["right"])),
        proposed=int(bool(q["active"])or any(x!=3 for x in q["issued"])),
        effect=int(bool(q["attempts"]or q["applied"]or q["submitted"]or art["marks"])),
        contacts=art["presses"],added=art["extra"],continued=art["after"],edges=w.stamp(q["steps"]),
        nav=len(scroll),earlier=sum(x[1]==53 for x in scroll),more=sum(x[1]==52 for x in scroll),
        valid=valid,subject=chosen,required=desired,match=int(chosen>=0 and art["right"][chosen]),
        literal=int(art["right"][desired]),abstain=miss,passed=target.get("passed",0),
        sent=target.get("delivery",0),matched=int(bool(control))))


def analyse(t,spec,sample,path,plan,tok):
    k=spec["case"]
    form=spec["panel"]
    a=sample
    assert a["case"]==k and a["layout"]==w.stamp(plan)and a["form"]==form
    req,hold,query=lab.cases.requests(form,k,plan)
    assert a["requests"]==w.stamp([req,hold,query])
    base=a["visits"]
    prefix_data=dict(logs=base[:3],elapsed=a["length"],proceed=int(len(base)>=3),origin=w.stamp(base[:3]),seal=hashed(path))
    head=prefix(defaultdict(list),tok,spec,plan,prefix_data)
    for label,rec in a["save"].items():
        state=H/path.with_name(path.stem+"_"+label+".npz")
        assert w.digest(state)==rec["file"]
        t["saves"].append(dict(**spec,position=label,**rec))
    p=performance(tok,plan,dict(through=base[:3],held=0),{})
    if len(base)==4:p+=performance(tok,dict(plan,posts=[plan["posts"][1]]),dict(through=[base[-1]],held=0),{})
    def mood(j):
        z=plan["display"][j]["scene"]
        return 265+(z*967)%270,170+(z*983)%113,72+2*((z*317)%26)
    pages=[]
    for j,(q,v)in enumerate(zip(base,p,strict=True)):
        # Each between() calls show(), which keeps a real empty leaf
        # in the stack if the opening turn made no submission.
        if j and not pages:pages.append("")
        label=("job","hello","story","aside")[j]
        msg=plan["posts"][1 if j==3 else j][0]
        measure(t,dict(**spec,branch=label),q,msg,v,pages or [""],head,mood(j),a["controls"].get("start%d"%j))
        if q["submitted"]:pages.insert(0,q["sent"])
        if j==2:story_pages=pages.copy()
    for b,q in sorted(a["probes"].items()):
        target={}
        msg=hold if b=="hold"else req
        if b in ("name","return"):
            msg=query
            target=performance(tok,plan,dict(through=base[:3]+[q],held=0),{})[-1]
        available=story_pages.copy()if b=="name"else pages.copy()
        if b=="return"and a["probes"]["delayed"]["submitted"]:
            available.insert(0,a["probes"]["delayed"]["sent"])
        measure(t,dict(**spec,branch=b),q,msg,target,available or [""],head,mood(3),a["controls"].get(b))
    story=base[2]["sent"]if len(base)>2 else ""
    v=facts.story(plan["original"],dict(text=story,reason="end"if len(p)>2 and p[2]["ended"]else"limit",ids=[],blocked=0))
    action=int(any(r[2]==1 for r in occurrences(story,plan["original"]["tool"])))
    t["logs"].append(dict(**spec,receipt=hashed(path),layout=a["layout"],ready=a["ready"],
          origin=head["origin"],turns=len(base)+len(a["probes"]),objects=head["objects"],subject=head["subject"],
          required=head["requested"],action=action,**{k:v[k]for k in ("structure","role","tool","signal",
          "sentences","words","name","repeats","named_again","detail")},story=w.stamp(story)))


def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        p=lab.site(Path(),i)
        if not (H/p/"port.json").exists():continue
        base=ports(t,i)
        for a in lab.actor.ARMS:
            arm=p/a
            if not (H/arm/"replay.json").exists():continue
            x,y=[report.read(arm/(k+".json"))for k in ("exam","replay")]
            v=x["proof"]
            assert v==y["proof"]and v["scripts"]==lab.scripts()and v["seed"]==i and v["arm"]==a
            assert v["port"]==hashed(p/"port.json")
            assert v["policy"]==base["index"][a if a in ("once","gru")else"twice"]["policy"]
            tag=dict(seed=i,arm=a)
            t["runs"].append(dict(**tag,policy=v["policy"],receipt=v["port"],scripts=w.stamp(v["scripts"]),
                exam=hashed(arm/"exam.json"),replay=hashed(arm/"replay.json"),seconds=x["seconds"],
                again=y["seconds"],parity=v["parity"],ticks=v["ticks"]))
            for form in lab.cases.PANELS:
                for k,task in enumerate(lab.cases.cases(form)):
                    key=form+"_%02d"%k
                    path=arm/(key+".json")
                    sample=report.read(path)
                    assert hashed(path)==v["cases"][key]
                    assert sample["controls"]==lab.verify(sample,H,i,a)
                    analyse(t,dict(**tag,panel=form,case=k),sample,path,task,tok)
    group(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),450):
            report.output("homeport_%s_%03d.csv"%(k,j//450+1),v[j:j+450])
    print("HOMEPORT",len(t["ports"]),len(t["runs"]),len(t["visits"]),t["decision"])


if __name__=="__main__":emit()
