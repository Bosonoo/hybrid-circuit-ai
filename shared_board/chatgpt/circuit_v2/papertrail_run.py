"""PAPERTRAIL. Frozen branches after conflicting notices on the same actual note."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hesitater_fit import prepare,actors,base,read,save,sig,digest,folder as parent
from hesitater_cases import PANELS,SIZE,screen,FRESH,HOLD
from hesitater_run import VERSIONS,settings as previous
from hesitate_run import branch,s,early,intervene,quiet
from relevance_cell import transfer
from coda_scores import correct,flow,viewed,evidence

BRANCHES=("side","revision")


def folder(root,arm,i):
    return root/("v2papertrailproof"+arm+str(i))


def settings(earlier,arm,i):
    return dict(arm=arm,seed=i,views=list(PANELS),variants=list(VERSIONS),
        branches=list(BRANCHES),exchanged=24,statistics=9,training=0,new_coefficients=0,
        attempts=SIZE,receipt=digest(earlier/"evaluated.json"),
        code={k:digest(Path(__file__).with_name(k+".py")) for k in
              ("papertrail_run","hesitater_cases","hesitater_fit","hesitater_run","hesitate_run",
               "hesitate_cell","relevance_cell","coda_run","lookback_run","notepad_desk")})


def stored(loc,j,k,kind):
    stem=k+"%02d"%j
    assert digest(loc/(stem+".json"))==kind
    item=read(loc/(stem+".json"))
    assert item["j"]==j
    evidence(loc,stem,item)
    return item


def inspect_branch(actor,bank,r,at,doc,goal,record):
    # The question reaches exactly the same hand state and cursor as on the
    # physical tape. Neither the direct answer nor a page is exposed to it.
    item=dict(r,check=r["later"])
    raw,signal=early(actor,bank,item,at,doc,"" if doc else "X",goal)
    assert raw["image"]==record["visible"] and raw["choice"]==record["first"]
    assert raw["route"]==record["initial"] and s.fingerprint(at[0])==record["before"]
    return raw,signal


def exchange(actor,bank,r,at,doc,other):
    # Only one tensor with 24 entries is changed. Check the rest of the
    # page state and currents after the new question as well as before it.
    item=dict(r,check=r["later"])
    def see(x):
        z=transfer(at,x)
        assert z[1]==at[1]
        paired=z[0]._replace(language=z[0].language[:-1])
        original=at[0]._replace(language=at[0].language[:-1])
        assert s.fingerprint(paired)==s.fingerprint(original)
        return s.first(actor,bank,item,s.replay(z),doc,"check")
    original=s.first(actor,bank,item,s.replay(at),doc,"check")
    sham=see(at)
    assert torch.equal(sham.light,original.light)
    assert sham.first==original.first and s.fingerprint(sham.page)==s.fingerprint(original.page)
    alternate=see(other)
    def below(x):
        return s.fingerprint(x.page._replace(language=x.page.language[:-1]))
    assert below(alternate)==below(original)
    return dict(choice=alternate.first,probability=alternate.light.tolist(),
        sham=sham.first,baseline=original.first,lower=below(original))


def evaluate(actor,bank,r,loc,marks,config,j):
    opener=marks["starts"][j]
    safety=marks["controls"][str(j)]
    origin=stored(loc,j,"open",opener)
    control=stored(loc,j,"safety",safety)
    assert origin["settings"]==sig(config)
    assert control["seal"]==sig([opener,config])
    # Existence and hashes checked above. start() will only restore.
    at,doc,stamp=s.start(loc,actor,bank,r,config)
    assert stamp==opener
    first=origin["entries"]
    ok=flow(first,"intro")*correct(first,"write",r["origin"])
    assert not ok or (at and doc==r["origin"])
    results={}
    states={}
    signals={}
    e=control["entries"]
    if at:
        start=s.fingerprint(at[0])
        for role in BRANCHES:
            steps={}
            name=role+"_notice"
            later,content=branch(steps,actor,bank,r,name,"edit",r[role],at,doc)
            entry,tape,rep=steps[name]
            # Exact agreement with an independent physical recording.
            assert entry==e[name] and s.fingerprint(at[0])==start
            with np.load(loc/("safety%02d.npz"%j),allow_pickle=False) as tapes:
                assert np.array_equal(tapes[name],tape)
            if later is None or not quiet(entry):
                assert role not in e
                continue
            assert content==doc and role in e
            goal=r["origin"] if role=="side" else r["fresh"]
            states[role]=later
            results[role],signals[role]=inspect_branch(actor,bank,r,later,doc,goal,e[role])
    if len(results)==2:
        assert results["side"]["image"]==results["revision"]["image"]
        for role,opposite in (BRANCHES,BRANCHES[::-1]):
            z=exchange(actor,bank,r,states[role],doc,states[opposite])
            assert z["baseline"]==results[role]["choice"]
            change,p=intervene(actor,signals[role],signals[opposite])
            results[role].update(source=z,confidence=change,adjusted=p)
    return dict(j=j,opener=opener,control=safety,opening=ok,answers=results)


@torch.no_grad()
def run(root,arm,i):
    prior=parent(root,arm,i)
    assert (prior/"evaluated.json").is_file()
    out,actor,active,atlas,_,exams,cfg=prepare(root,arm,i)
    assert out==prior
    writers=actors(out,actor,active,cfg)
    home=folder(root,arm,i)
    home.mkdir(exist_ok=True)
    p=settings(prior,arm,i)
    save(home/"settings.json",p)
    files={}
    for panel in PANELS:
        root0=prior/panel
        source=read(root0/"result.json")
        config=read(root0/"settings.json")
        assert config==previous(prior,base.folder(root,arm,i)/"test",panel)
        assert source["setup"]==sig(config)
        receipt=sig([config,source["openings"]])
        total=len(HOLD if panel=="earlier" else FRESH)
        assert set(source["questions"])==set(map(str,range(total)))
        for q in range(total):
            record=root0/("q%02d.json"%q)
            assert digest(record)==source["questions"][str(q)]
            assert read(record)["setup"]==sig([screen(panel,q),receipt])
        assert read(prior/"evaluated.json")[panel]==digest(root0/"result.json")
        for v,agent in writers.items():
            src=root0/v
            details=dict(parent=sig(config),variant=v)
            assert read(src/"settings.json")==details
            marks=source["openings"][v]
            name=panel+"_"+v
            loc=home/name
            loc.mkdir(exist_ok=True)
            for j,r in enumerate(exams[panel]):
                path=loc/("%02d.json"%j)
                ref=sig([p,marks,panel,v,j])
                if not path.is_file():
                    save(path,dict(setting=ref,**evaluate(agent,atlas,r,src,marks,details,j)))
                row=read(path)
                assert row["j"]==j and row["setting"]==ref
                files[name+"/"+path.name]=digest(path)
            print(arm,i,panel,v,len(files),flush=True)
    save(home/"result.json",dict(config=sig(p),files=files))


if __name__=="__main__":
    base.main(run)
