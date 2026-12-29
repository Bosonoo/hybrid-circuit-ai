"""TEACUP. One response per counterfactual. An examiner never acts or stores over live state."""
from pathlib import Path
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_run as prior
import switchplate_say as base
from teatime_run import (pin,hear,desk,identity,cases,sha,
                         sim,save,setup,torch,fingerprint)

ROOT="v2teacup30"
CONDITIONS=("direct","mouth","supply","bare")


def place(h,i):
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h
    d=h/ROOT/str(i)
    assert d.resolve()==d and all(not (p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def protect(d,t,old=0.):
    assert max(time.monotonic()-t,old)<7200 and shutil.disk_usage(d).free>17*2**30+8*2**20
    assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())<120*2**20


def load(h,i):
    assert cases.audit()==prior.STAMP
    path=prior.folder(h,i)
    signed=hear.lab.sealed(path/"check.json")["proof"]
    assert signed["script"]==sha(Path(prior.__file__)) and signed["intake"]==sha(Path(cases.__file__))
    assert signed["parent"]==sha(Path(desk.__file__)) and signed["engine"]==str(torch.__version__)
    actual=[prior.sealed(path,signed,"direct",j,"exam")for j in range(16)]
    model,rec=hear.grouped(lambda:hear.lab.load(h,i,"returning","joint"))
    assert rec["sha"]==signed["pack"] and signed["author"]==identity(model)
    assert signed["direct"]==fingerprint(model.author.command.state_dict())
    cfg=dict(seed=i,pack=signed["pack"],base=pin(signed),history=pin([r["digest"]for r in actual]),
             author=signed["author"],code=sha(Path(__file__)),say=sha(Path(base.__file__)),
             relay=sha(Path(base.recent.__file__)),deck=cases.audit(),engine=str(torch.__version__))
    return model,cfg,[r["proof"]["log"]for r in actual]


@contextmanager
def cut(author,name):
    assert name in CONDITIONS
    with ExitStack()as context:
        if name in ("mouth","bare"):
            original=author.net.relay.forward
            def echo(v,raw,*args):
                _,choice=original(v,raw,*args)
                return raw.float(),choice
            # Keep all original computations through the first response and the same
            # step-by-step integration. Cut only their influence at the output mix.
            context.enter_context(patch.object(author.net.relay,"forward",echo))
            context.enter_context(patch.object(base.recent,"project",lambda module,p,raw,sig:raw.float()))
        if name in ("supply","bare"):
            before=author.drive
            context.enter_context(patch.object(author,"drive",lambda *args:torch.zeros_like(before(*args))))
        yield


def session(author,j,source,reverse):
    entries=[]
    live=None
    for k,(text,target)in enumerate(zip(cases.deck()[j],source,strict=True)):
        before=fingerprint(live)if live is not None else None
        assert before==target["before"]
        answers={}
        keep=None
        for name in (CONDITIONS[::-1]if reverse else CONDITIONS):
            with cut(author,name):
                answer,state,_=hear.earlier.runline(author,text,live)
            assert not live or fingerprint(live)==before
            assert answer["before"]==before and answer["query"]==target["query"]
            if name=="direct":
                assert answer==target
                keep=state
            if name in ("mouth","bare"):
                assert answer["base"]==answer["raw"]
                if name=="mouth":assert answer["raw"][0]==target["base"][0]
            for key in ("order","prob","bank","signals","internal"):
                assert target[key]==answer[key]
            answers[name]=answer
        assert answers["bare"]["base"][0]==answers["supply"]["base"][0]
        assert fingerprint(keep)==target["reply"]["state"]
        live=keep
        entries.append(answers)
    return entries


def piece_check(author):
    # Used after all emissions. Each ordinary one-word target has an unambiguous spelling.
    words=("Pip","Friday","blue","green","bakery","station","Robin","Star")
    return [sorted({int(author.lex.ids(u)[0])for u in (w,w.lower())})for w in words]


@torch.no_grad()
def run(h,i,stage):
    assert stage in ("exam","repeat") and not sys.flags.optimize
    t=time.monotonic()
    d=place(h,i)
    protect(d,t)
    actor,cfg,ref=load(h,i)
    reverse=stage=="repeat"
    step=-1 if reverse else 1
    times={}
    log={}
    with sim.model.routed(actor.author.net,"slow"),desk.linked(actor,actor.author.command,"direct")as (_,parent):
        assert parent==cfg["author"]
        for j in range(len(cases.deck()))[::step]:
            path=d/f"{stage}_{j}.json"
            assert path==path.resolve()
            if not path.exists():
                start=time.monotonic()
                data=session(actor.author,j,ref[j],reverse)
                record=dict(cfg=pin(cfg),j=j,replies=data)
                if reverse:assert record==hear.lab.sealed(d/f"exam_{j}.json")["proof"]
                protect(d,t)
                save(path,dict(proof=record,digest=pin(record),seconds=time.monotonic()-start))
            row=hear.lab.sealed(path)
            assert row["proof"]["cfg"]==pin(cfg) and row["proof"]["j"]==j
            assert [e["direct"]for e in row["proof"]["replies"]]==ref[j]
            if reverse:assert row["proof"]==hear.lab.sealed(d/f"exam_{j}.json")["proof"]
            log[j]=row["digest"]
            times[j]=row["seconds"]
            protect(d,t,sum(times.values()))
            print("TEACUP",i,stage,j,round(sum(times.values()),1),flush=True)
    assert identity(actor)==cfg["author"]
    end=d/(stage+".json")
    assert end==end.resolve()
    summary=dict(config=cfg,items=[log[j]for j in range(16)],marks=piece_check(actor.author))
    if reverse:assert summary==hear.lab.sealed(d/"exam.json")["proof"]
    protect(d,t,sum(times.values()))
    if not end.exists():save(end,dict(proof=summary,digest=pin(summary),seconds=sum(times.values())))
    assert hear.lab.sealed(end)["proof"]==summary


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
