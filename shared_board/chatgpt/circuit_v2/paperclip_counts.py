"""PAPERCLIP. Recount all contact and direct outcomes from anonymous tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paperclip_cases import PANELS,LANG,CUTS,tasks,syllabus,intended,pin
from loom_counts import rows,buckets

RAW=("runs","sites","times","replies")
COLUMNS=("complete","shorts","delivered","stories","right","ready","accessible","clipped",
         "extra","quiet","sent","broken","stopped","command","wrong","missing","unsafe")


def total(runs,sites,times,replies):
    models={r["seed"]:r for r in rows("models","streetcar")}
    past={(r["seed"],r["dataset"],r["j"]):r for r in rows("visits","settype")if r["mode"]=="forward"}
    arms=buckets(sites,"seed","cut","panel")
    scripts=buckets(times,"seed","arm","panel")
    words=buckets(replies,"seed","arm","panel")
    visits=[];results=[];senses=[];compares=[];gates=[];letters=[]
    assert runs and len(arms)==len(scripts)==len(words)==len(PANELS)*len(CUTS)*len(runs)
    assert len({v["seed"]for v in runs})==len(runs)
    for run in runs:
        i=run["seed"]
        assert run["pack"]==models[i]["pack"]and run["model"]==models[i]["model"]
        assert run["schedule"]==syllabus(i)and run["n"]==52766459
        assert run["sites"]==pin([u for u in sites if u["seed"]==i])
        assert run["times"]==pin([u for u in times if u["seed"]==i])
        assert run["replies"]==pin([u for u in replies if u["seed"]==i])
        done={}
        for mode in LANG:
            records=[u for u in times if u["seed"]==i and u["arm"]==mode]
            assert all(1<=sum(r[q]for r in records)<=3600000+len(records)for q in ("ms","again"))
        for p in PANELS:
            deck=tasks(i,p)
            order=[(j,k)for j,t in enumerate(deck)for k in range(len(t["turns"]))]
            for a in CUTS:
                f=arms[i,a,p]
                assert [(r["j"],r["k"])for r in f]==order
                for r in f:
                    j,k=r["j"],r["k"]
                    role,_=intended(p,deck[j],k)
                    assert r["expect"]==role and r["short"]==int(role>=2)
                    assert r["command"]==int(role==r["speaker"])and 0<=r["speaker"]<=4
                    assert 0<=r["miss"]<=r["length"]<=5
                    assert r["ready"]==int(role>=2 and not r["miss"])
                    assert r["triple"]<=r["object"]<=int(role==0)
                    assert r["cue"]==pin(deck[j]["turns"][k][1])
                ref=arms[i,"present",p]
                measurements=("command","short","ready","triple","object","read","hold")
                senses.append(dict(seed=i,panel=p,cut=a,n=len(f),eligible=sum(v["expect"]>=0 for v in f),
                   stories=sum(r["expect"]==0 for r in f),**{q:sum(v[q]for v in f)for q in measurements},
                   joint=sum(v["ready"]*v["command"]for v in f),
                   restored=sum(s["ready"]>r["ready"]for r,s in zip(ref,f,strict=True)),
                   lost=sum(s["ready"]<r["ready"]for r,s in zip(ref,f,strict=True))))
            for a in LANG:
                k0=i,a,p
                f=arms[i,("native"if a in ("native","joint")else "present"),p]
                t=scripts[k0];out=words[k0]
                assert len(t)==len(deck)and [(r["j"],r["k"])for r in out]==order
                tag=dict(seed=i,arm=a,panel=p)
                by=buckets(out,"j");at=buckets(f,"j")
                group=[]
                for j,(task,tm)in enumerate(zip(deck,t,strict=True)):
                    data=by[j,];contact=at[j,]
                    assert j==tm["j"]and tm["task"]==pin(task)and tm["items"]==pin(data)
                    assert tm["control"]==int(a=="present"and p!="fresh")
                    for r,y in zip(data,contact,strict=True):
                        assert y["cue"]==r["cue"]and r["name"]==task["turns"][r["k"]][0]
                        assert r["accessible"]==int(y["ready"]and not r["complete"])
                        assert r["story"]==int(y["expect"]==0)
                        assert r["quiet"]==int(y["expect"]in (-1,1))and r["sent"]==r["quiet"]*r["issued"]
                        assert r["unsafe"]==int(r["sent"]or r["broken"]>0)
                        assert 0<=r["clipped"]+r["extra"]<=y["short"]and 1<=r["produced"]<=128
                        if y["short"]:
                            letters.append(dict(**tag,j=j,k=r["k"],name=r["name"],ready=y["ready"],
                               command=y["command"],word=r["complete"],clipped=r["clipped"],extra=r["extra"],
                               broken=r["broken"],size=y["length"],produced=r["produced"]))
                    first=next((r["name"]for r in data if not r["complete"]),"ok")
                    one=dict(**tag,j=j,n=len(data),complete=int(first=="ok"),first=first,
                        shorts=sum(y["short"]for y in contact),stories=sum(z["story"]for z in data),
                        delivered=sum(y["short"]*r["complete"]for r,y in zip(data,contact,strict=True)),
                        right=sum(r["story"]*r["complete"]for r in data),
                        ready=sum(y["ready"]for y in contact),
                        command=sum(y["command"]for y in contact),
                        wrong=sum(1-y["command"]for y in contact if y["expect"]>=0),
                        missing=sum(not r["issued"]and not r["quiet"]for r in data),
                        **{key:sum(r[key]for r in data)for key in
                            ("accessible","clipped","extra","sent","broken","quiet","unsafe","stopped")})
                    group.append(one)
                visits.extend(group)
                done[p,a]=group
                size=4 if p not in PANELS[:2]else 2
                joint=sum(all(q["complete"]for q in group[j:j+size])for j in range(0,len(group),size))
                results.append(dict(**tag,n=len(t),turns=len(out),joint=joint,ms=sum(r["ms"]for r in t),
                       again=sum(r["again"]for r in t),**{q:sum(r[q]for r in group)for q in COLUMNS}))
            for old,new in (("present","native"),("present","forward"),("forward","joint"),("native","joint"),
                            ("present","joint"),*(("settype",a)for a in LANG if p in PANELS[:2])):
                previous=done[p,old]if old!="settype"else[past[i,p,j]for j in range(len(deck))]
                pair=list(zip(previous,done[p,new],strict=True))
                compares.append(dict(seed=i,panel=p,control=old,arm=new,n=len(deck),
                      before=sum(r["complete"]for r,s in pair),after=sum(s["complete"]for r,s in pair),
                      repairs=sum(s["complete"]>r["complete"]for r,s in pair),
                      spoils=sum(s["complete"]<r["complete"]for r,s in pair)))
        for a in LANG[1:]:
            change={r["panel"]:r for r in compares if r["seed"]==i and r["control"]=="present"and r["arm"]==a}
            delta=[change[p]["after"]-change[p]["before"]for p in PANELS[:2]]
            unsafe=sum(r["unsafe"]for p in PANELS for r in done[p,a])
            losses=[change[p]["spoils"]for p in PANELS[2:]]
            gates.append(dict(seed=i,arm=a,older=delta[0],fresh=delta[1],unsafe=unsafe,
                split_lost=losses[0],return_lost=losses[1],cancel_lost=losses[2],
                passed=int(delta[0]>=4 and delta[1]>=8 and max(losses)<=2 and not unsafe)))
    return dict(reads=senses,visits=visits,letters=letters,summary=results,changes=compares,gate=gates)


def verify(prefix="paperclip"):
    tables=total(*(list(rows(k,prefix))for k in RAW))
    for k,t in tables.items():assert t==list(rows(k,prefix)),k
    for g in tables["gate"]:print(prefix.upper(),g)


if __name__=="__main__":verify()
