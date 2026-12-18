"""Re-use a physical key lesson when both an incoming note and an answer change type."""
import argparse
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from alias_memory import archive
from fit_mature import parent_check
import mirror_window as ui
from mirror_visits import hidden,measure,tally
import paper_window as w
from read_reply import conversation
from trainer import now
import type_study


PANEL={"check":(8,(17922179,)),"dev":(64,(17942191,17962201))}
EFFECTS=("clean","wrong","missing","late_wrong","foreign","plain")
SWAPS=("question","reply","familiar")
CONTROL=("erased","sham","shuffled")
ARMS=EFFECTS+SWAPS+CONTROL


def pads(device,face):
    base=w.Pad(device)
    new=w.Pad(device)
    new.glyphs[:2].copy_(new.glyphs[face:face+1].expand_as(new.glyphs[:2]).clone())
    # Leave the keyboard and the atlas in the output area alone. The
    # paper font indexes only simulator-side rendering of typed keys.
    return base,new


def shown(pad,new,face,questions,salt,arm):
    style=arm if arm in EFFECTS else "clean"
    source=pad if arm in ("familiar","reply") else new
    frame=ui.sheet(source,questions,salt,style,ui.palette(pad))
    if arm not in ("familiar","question"):
        frame=frame._replace(font=torch.full_like(frame.font,face))
    return frame,style


def personal(st):
    return torch.cat([x.flatten(1) for x in (st.recent,st.extra_ink,archive(st))],1)


def imprint(y):
    return hashlib.sha256(y.contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    stage=d["config"]["stage"]
    kind=stage.removeprefix("rehearse_")
    assert kind in ("contacttime","reflect","backoff","width","distinguish","credible")
    source=parent_check(a.checkpoint,kind+".json")
    assert source["verified"]
    if kind=="credible":
        proof_parent=parent_check(source["checkpoint_parent"],"backoff.json")
        assert source["source"]==proof_parent["sha256"] and source["repeated"]
    if kind in ("width","distinguish"):
        from lineage import ancestor
        assert ancestor(source,"scriber")["scores"]["passed"]
    n,origins=PANEL[a.split]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=dict(seed=net.core.seed,stage=stage,checkpoint=a.checkpoint,digest=source["sha256"],
         device=a.device,n=n,origins=origins,face=a.face,ticks=ui.TICKS,arms=a.tests,split=a.split,
         eager=a.eager,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**cfg,sources=ck.source(),at=now()))
    pad,new=pads(a.device,a.face)
    classroom=None
    loop=None
    for origin in origins:
        bank={}
        for arm in a.tests:
            start=time.perf_counter()
            method=arm if arm in CONTROL else "learn"
            if method not in bank:
                before,study,classroom=type_study.study(net,pad,origin,a.face,method,n,classroom)
                bank[method]=before,study
                ck.record(folder/f"lesson_{origin}_{method}.json",dict(origin=origin,lesson=method,**study))
            state,study=bank[method]
            reference=personal(state.live)
            drift=reference.new_zeros((n,),dtype=torch.bool)
            rows=[]
            proof=hashlib.sha256()
            gap=0.
            for turn,(text,expected) in enumerate(conversation(n)):
                case,mode=shown(pad,new,a.face,text,origin+turn*2017,arm)
                for item in case:
                    proof.update(item.cpu().numpy().tobytes())
                entry=ui.begin(net,case,state)
                assert entry.live is state.live and entry.body is state.body
                if not turn:
                    # Probe hidden controls with the actual page visible.
                    twin=entry._replace(t=case.reveal)
                    gap=hidden(net,pad,case,twin)
                if loop is None:
                    loop=ui.Roll(net,pad,case,graph=not a.eager)
                state,tape=loop.run(case,entry)
                rows.append(measure(pad,mode,turn,tape,expected,text,state,case.when.tolist()))
                drift|=(personal(state.live)!=reference).any(1)
            stats=tally(rows)
            stats["drift"]=int(drift.sum())
            stats["qualified"]=bool(study["passed"] and stats["passed"] and stats["drift"]==0)
            assert torch.equal(personal(bank[method][0].live),reference)
            bundle=dict(origin=origin,arm=arm,lesson=method,mode=mode,hidden=gap,light=proof.hexdigest(),
                 before=imprint(reference),after=imprint(personal(state.live)),
                 summary=stats,rows=rows,seconds=time.perf_counter()-start)
            ck.record(folder/f"turns_{origin}_{arm}.json",bundle)
            print(a.name,origin,arm,stats["visits"],"read",stats["read"],"exact",stats["exact"],
                  "back",stats["attempt"],"drift",stats["drift"],stats["reason"],
                  round(bundle["seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--face",type=int,choices=(2,3),default=2)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--split",choices=PANEL,default="check")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--tests",choices=ARMS,nargs="+",default=ARMS)
    run(p.parse_args())
