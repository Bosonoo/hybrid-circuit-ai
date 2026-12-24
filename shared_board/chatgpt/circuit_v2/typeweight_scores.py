"""TYPEWEIGHT. Exact exposures, timings, checks, free replies and earlier answers."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import typeweight_train as model
import braidr_scores as earlier
from braidr_scores import report,g,digest,read,HERE,ROOT,Tokenizer,grade,np,torch,freeze
from test_typeweight_public import calculate,MIX,NAMES


def grade_audit(t,i,src):
    a=src/"audit/check.json"
    q=read(a)["proof"]
    x=q["audit"]
    conf=q["plan"]
    assert conf["program"]==model.scripts()and conf["seed"]==i
    assert conf["parent"]==digest(ROOT/f"v2braid{i}"/"linked/check.json")
    assert q["old"]==digest(ROOT/f"v2braid{i}"/"twice/fit.json")
    assert conf["evidence"]==model.w.stamp(x["records"])
    for k,v in q["controls"].items():
        assert v["first"][5]==0 and v["second"][5]>0
    t["audit"].append(dict(seed=i,checks=q["parity"],causal=q["causal"],file=digest(a),
       origin=q["old"],evidence=conf["evidence"],weights=conf["mark"],order=conf["exposure"],
       **{k:v for k,v in x.items()if k!="records"}))
    for z in x["records"]:t["lesson"].append(dict(seed=i,**z))
    return q


def grade_fit(t,i,k,src,control):
    d=src/k
    pre,after=[read(d/(s+".json"))for s in ("pre","fit")]
    u,v=pre["proof"],after["proof"]
    props=v["spec"]
    assert u["spec"]==props and props["plan"]==control["plan"]
    assert props["checks"]==[digest(ROOT/f"v2typeweight{j}"/"audit/check.json")for j in range(1,4)]
    assert props["variant"]==model.ARMS[k]and props["arm"]==k
    assert u["point"]==digest(d/"point100.pt")and v["trained"]==digest(d/"extra.f32")
    assert v["origin"]==digest(d/"pre.json")
    assert u["restart"]==v["restart"]and u["trace"][100:]==v["trace"][:10]
    tag=dict(seed=i,arm=k)
    for p,(receipt,n)in enumerate(((u,110),(v,924))):
        assert len(receipt["trace"])==n
        for j,(loss,norm,first,good,pieces,grad,verbal,aux,num,jobsall,jobs,tools,effects,idle)in enumerate(receipt["trace"]):
            t["steps"].append(dict(**tag,step=100*p+j+1,loss=loss,norm=norm,first=first,good=good,
                    pieces=pieces,grad=grad,verbal=verbal,aux=aux,active=num,posts=jobsall,job=jobs,
                    tool=tools,effect=effects,idle=idle))
    t["fits"].append(dict(**tag,start=props["entry"],trained=v["trained"],params=props["count"],
         anchor=u["anchor"],restart=u["restart"],spec=model.w.stamp(props),point=u["point"],
         prior=v["origin"],fit=digest(d/"fit.json"),seconds=pre["seconds"]+after["seconds"]))
    return v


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
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        src=ROOT/f"v2typeweight{i}"
        if not (src/"audit/check.json").exists():continue
        c=grade_audit(t,i,src)
        earlier0=ROOT/f"v2braidr{i}"
        fits={a:grade_fit(t,i,a,src,c)for a in NAMES[1:]if (src/a/"fit.json").exists()}
        if not fits:continue
        practice=g.views(i,read(ROOT/f"v2foreshadow{i}/deck.json")["stories"])
        mask=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
        if (earlier0/"twice/replay.json").is_file():replay(t,i,"normal",earlier0,tok,mask,practice,None)
        for a,fit in fits.items():
            if (src/a/"replay.json").is_file():replay(t,i,a,src,tok,mask,practice,fit)
    calculate(t)
    return t


def emit():
    t=collect()
    for k,values in t.items():
        for j in range(0,len(values),1000):
            report.output("typeweight_%s_%03d.csv"%(k,j//1000+1),values[j:j+1000])
    print("TYPEWEIGHT",len(t["audit"]),len(t["fits"]),len(t["runs"]),t["decision"])


if __name__=="__main__":emit()
