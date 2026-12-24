"""FIRSTTELL. Check teacher trajectories, actual optimisation and free-generation histories."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import firsttell_train as model
from firsttell_train import cases,t
from braidr_scores import report,g,digest,read,HERE,ROOT,Tokenizer,grade,np,torch,freeze
from test_firsttell_public import verify,MIX,NAMES


def cache(stats,i,folder,tok):
    entries={}
    deck=[]
    for phase in ("check","collect"):
        file=folder/(phase+".json")
        if not file.is_file():break
        r=read(file)
        p=r["proof"]
        assert p["files"]==t.scripts() and p["seed"]==i
        ctrl=p["policy"]
        assert digest(ROOT/f"v2braid{i}"/"twice/fit.json")==ctrl["trained"]
        assert ctrl["calibration"]==digest(ROOT/f"v2inrush{i}/replay.json")
        for k,v in ctrl["scripts"].items():assert digest(HERE/(k+".py"))==v
        if phase=="check":
            deck=list(cases.practice(tok,p["cols"],i))
        assert len(p["batches"])==(1 if phase=="check"else 32)
        for j,d in enumerate(p["batches"]):
            paired,attr=deck[j]
            assert attr.items()<=d.items()
            a,b=d["forward"],d["reverse"]
            for name,rows in zip(cases.DIRECTIONS,paired,strict=True):
                z=d[name]
                assert z["posts"]==model.w.stamp([[v[k][0]for v in rows]for k in range(3)])
                assert z["replies"]==sum(1+len(tok.encode(v[1]).ids)for row in rows for v in row)
                assert z["tape"]==16+sum(4+len(tok.encode(v[0]).ids)+len(tok.encode(v[1]).ids)for row in rows for v in row)
                if phase=="collect":
                    assert z["file"]==digest(folder/(name+"_%02d.npz"%j))
                    if j==0:assert entries["check"]["batches"][0][name].items()<=z.items()
            assert all(a[k]==b[k]for k in ("ticks","replies","tape"))
            stats["exposure"].append(dict(seed=i,phase=phase,**attr,forward=a["seen"],reverse=b["seen"],
                first=model.w.stamp(a["traces"]),last=model.w.stamp(b["traces"]),
                ticks=a["ticks"],tape=a["tape"],replies=a["replies"]))
        head=p["batches"][0]
        audits=[head[k]["audit"]for k in cases.DIRECTIONS]
        stats["cache"].append(dict(seed=i,phase=phase,parent=ctrl["parent"],role=ctrl["head"],
            columns=len(p["cols"]),params=ctrl["total"],source=digest(file),
            n=len(p["batches"]),pieces=sum(z["forward"]["tape"]for z in p["batches"]),
            answers=sum(z["forward"]["replies"]for z in p["batches"]),
            first=audits[0]["baseline"],last=audits[1]["baseline"],gap=max(v["gap"]for v in audits),
            **{k:min(v[k]for v in audits)for k in ("labels","future","identity")},seconds=r["seconds"]))
        entries[phase]=p
    return entries,deck


def fitting(t,i,a,d):
    x,y=[read(d/(name+".json")) for name in ("pre","fit")]
    first,last=x["proof"],y["proof"]
    spec=first["spec"]
    assert spec==last["spec"]and spec["method"]==a and spec["seed"]==i
    assert spec["old"]==digest(ROOT/f"v2braid{i}"/cases.TYPE[a]/"fit.json")
    assert spec["source"]==digest(Path(model.__file__))and spec["rate"]==.0015
    assert spec["order"]==model.w.stamp(model.plan(i))
    assert first["point"]==digest(d/"point100.pt")
    assert last["origin"]==digest(d/"pre.json")and last["trained"]==digest(d/"extra.f32")
    assert first["restart"]==last["restart"]and first["trace"][100:]==last["trace"][:10]
    order=model.plan(i)
    for q in first["trace"]+last["trace"]:
        loss,norm,onset,right,n,grad,verbal,aux,active,posts,job,item,effect,blank=q["values"]
        assert q["batch"]==order[q["step"]-1]
        t["steps"].append(dict(seed=i,arm=a,step=q["step"],batch=q["batch"],loss=loss,norm=norm,
            first=onset,good=right,n=n,grad=grad,verbal=verbal,aux=aux,active=active,posts=posts,
            job=job,item=item,effect=effect,blank=blank))
    t["fits"].append(dict(seed=i,arm=a,params=spec["params"],order=spec["order"],start=spec["start"],
        features=spec["features"],trained=last["trained"],restart=first["restart"],point=first["point"],
        anchor=first["anchor"],fit=digest(d/"fit.json"),prior=last["origin"],seconds=x["seconds"]+y["seconds"]))
    return last


def replay(t,i,k,folder,tok,mask,practice,fit):
    experiment="twice"if k in MIX else k
    root=folder/("twice"if k=="normal"else k)
    x,y=[read(root/(v+".json"))for v in ("exam","replay")]
    proof=x["proof"]
    assert proof==y["proof"]and proof["seed"]==i
    assert proof["arm"]==("twice"if k=="normal"else k)
    assert all(digest(HERE/(s+".py"))==v for s,v in proof["scripts"].items())
    assert proof["check"]==digest(ROOT/f"v2braid{i}"/"linked/check.json")
    if k!="normal":
        assert proof["trained"]==digest(root/"fit.json")and proof["head"]==fit["trained"]
        assert proof["fit_plan"]==model.w.stamp(fit["spec"])
        assert proof["reference"]["trained"]==digest(ROOT/f"v2braid{i}"/experiment/"fit.json")
    assert proof["restart"]["proof"]==digest(root/"pending.npz")
    with np.load(root/"pending.npz",allow_pickle=False)as restart:
        assert freeze(torch.from_numpy(restart["values"]))==proof["restart"]["state"]
        assert freeze(torch.from_numpy(restart["numbers"]))==proof["restart"]["stream"]
    assert len(proof["panels"])==14
    batch={}
    local=defaultdict(list)
    label=dict(seed=i,arm=experiment)
    for name,d in sorted(proof["panels"].items()):
        src=root/(name+".json")
        assert d==digest(src)
        q=read(src)
        batch[name]=q
        f,j=name.rsplit("_",1)
        if f=="retained":g.old(local,label,tok,mask,(f,0,int(j)),q)
        else:grade(local,label,q,f,int(j),tok,mask,practice)
    assert batch["return_0"]["story_post"]["acquired"]==proof["restart"]["state"]
    if k in MIX:
        for d in range(4):
            assert batch[f"return_{d}"]["source"]==batch[f"return_{d^2}"]["story_post"]["drive"]
    for key in ("items","old"):
        t[key].extend(dict(z,arm=k)for z in local[key])
    t["runs"].append(dict(seed=i,arm=k,params=proof["total"],state=proof["width"],
                     ticks=proof["steps"],exam=digest(root/"exam.json"),replay=digest(root/"replay.json"),
                     writer=proof["parent"],brain=proof["net"],bank=proof["bank"],code=model.w.stamp(proof["scripts"]),
                     drive=proof["head"],deck=proof["deck"],restart=proof["restart"]["state"],
                     seconds=x["seconds"],again=y["seconds"]))


def collect():
    s=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        folder=ROOT/f"v2firsttell{i}"
        entries,deck=cache(s,i,folder,tok)
        if not entries:continue
        fitted={a:fitting(s,i,a,folder/a) for a in NAMES[1:]if (folder/a/"fit.json").is_file()}
        if not fitted:continue
        mask=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
        lib=g.views(i,read(ROOT/f"v2foreshadow{i}/deck.json")["stories"])
        for z,attr in deck:
            for trial in z[0]:
                example=trial[-1][1]
                assert trial[-1][-1]==0
                lib[0].add(" ".join(g.c.words(example)))
                lib[1].update(g.grade.sentences(example))
                lib[2].update(g.grade.ngrams(example,6))
        replay(s,i,"normal",ROOT/f"v2braidr{i}",tok,mask,lib,None)
        for a,v in fitted.items():
            if (folder/a/"replay.json").is_file():replay(s,i,a,folder,tok,mask,lib,v)
    verify(s)
    return s


def emit():
    s=collect()
    for k,data in s.items():
        for j in range(0,len(data),1200):
            report.output("firsttell_%s_%03d.csv"%(k,1+j//1200),data[j:j+1200])
    print("FIRSTTELL",len(s["cache"]),len(s["fits"]),len(s["runs"]),s["decision"])


if __name__=="__main__":emit()
