"""SHIPMATE. Release decision, delivery and failure counts and hashes only."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shipmate_run as lab
from homeport_scores import report,H,hashed,Tokenizer
from broadsheet_scores import performance,short,words
from test_shipmate_public import grade


def measure(tag,plan,task,k,r,tok):
    z=r["row"]
    assert z["target"]==lab.w.stamp(task)
    want=lab.WANT[k%8]
    assert want in (0,1)
    school=dict(plan,posts=[(task,"job")])
    base=performance(tok,school,dict(through=[z],held=0),{})[0]
    right=want*base["right"]
    success=want*base["passed"]
    delivered=base["delivery"]
    rival=int(want and delivered and not success and short(z["sent"])==plan["original"]["rival"])
    assert not delivered or words(tok,z["issued"])==z["sent"]
    arg=max(range(3),key=z["decision"].__getitem__)if z["accepted"]else -1
    ink=z["ink"]
    return dict(**tag,n=k,want=want,screen=r["screen"],same=r["eq"],raw=arg,
      **{a:z[a]for a in ("target","before","full","actions","after","result","reason","mode","edge",
        "visible","accepted","elapsed","motion","pressed","active","attempts","applied","typed",
        "submitted","held","fields","missing","blocked","waiting","doubled","dropped","retries","issue",
        "tested","agreed","took")},
      speech=sum(int(t!=3)for t in z["issued"]),issued=lab.w.stamp(z["issued"]),sent=lab.w.stamp(z["sent"]),
      marks=ink["marks"],opened=ink["opened"],down=sum(int(t[1]==1)for t in z["steps"]),
      up=sum(int(t[1]==-1)for t in z["steps"]),right=right,correct=success,delivered=delivered,
      rival=rival,other=want*delivered-rival-success)


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for arm in lab.port.ARMS:
            p=lab.site(Path(),i)/arm
            if not(H/p/"replay.json").exists():continue
            x,y=[report.read(p/(s+".json"))for s in ("exam","replay")]
            v=x["proof"]
            assert v==y["proof"]and v["seed"]==i and v["arm"]==arm and v["scripts"]==lab.scripts()
            info=report.read(p/"port.json")
            assert info["policy"]==v["policy"]==lab.w.digest(H/p/"policy.zip")
            assert info["scripts"]==lab.port.scripts()and hashed(p/"port.json")==v["port"]
            assert info["arm"]==arm and info["seed"]==i and info["reader"]==v["reader"]
            prev=lab.earlier.ref.root(Path(),i)
            gate=lab.earlier.site(Path(),i)
            old=report.read(prev/"replay.json")["proof"]
            cue=report.read(gate/"replay.json")["proof"]
            assert hashed(prev/"replay.json")==v["prior"] and hashed(gate/"replay.json")==info["portvoice"]
            assert info["source"]["policy"]==old["policy"]==cue["policy"]
            for what,key in (("prev",prev),("gate",gate)):
                assert report.read(key/"exam.json")["proof"]==(old if what=="prev"else cue)
            dog=lab.port.dog.root(Path(),i)
            q=report.read(dog/"repeat.json")
            assert hashed(dog/"repeat.json")==info["dog"]and q==report.read(dog/"fit.json")
            base=dict(seed=i,arm=arm)
            t["runs"].append(dict(**base,policy=v["policy"],port=v["port"],parent=old["policy"],
                source=info["portvoice"],earlier=v["prior"],reader=v["reader"],dog=info["dog"],
                device=info["device"],steps=v["steps"],scripts=lab.w.stamp(v["scripts"]),
                exam=hashed(p/"exam.json"),replay=hashed(p/"replay.json"),seconds=x["seconds"],again=y["seconds"]))
            tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
            for form in lab.hp.cases.PANELS:
                for j,plan in enumerate(lab.hp.cases.cases(form)):
                    key=form+"_%02d"%j
                    name=key+".json"
                    d=report.read(p/name)
                    assert hashed(p/name)==v["cases"][key] and d["j"]==j and d["form"]==form
                    assert d["layout"]==lab.w.stamp(plan)
                    before=report.read(prev/name)
                    assert d["prior"]==hashed(prev/name)==old["cases"][key]
                    tag=dict(**base,panel=form,j=j,layout=d["layout"],receipt=hashed(p/name))
                    prompts=lab.messages(form,j,plan)
                    for n in lab.OPEN:
                        r=d["cases"][str(n)]
                        b=cue["examples"][key][str(n)]
                        assert r["screen"]==b["frame"]
                        msg=prompts[n//8][n%8]
                        assert lab.w.stamp(msg)==b["input"]
                        if b["volts"]:assert b["volts"][arm]==r["row"]["decision"]
                        if n in lab.OLD:
                            ref=before["cases"][lab.OLD[n]]["row"]
                            assert int(all(ref[a]==r["row"][a]for a in lab.hp.MATCH))==r["eq"]
                        t["turns"].append(measure(tag,plan,msg,n,r,tok))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),440):
            report.output("shipmate_%s_%03d.csv"%(k,1+j//440),rows[j:j+440])
    print("SHIPMATE",len(t["runs"]),len(t["turns"]),t["decisions"])


if __name__=="__main__":emit()
