"""WINGSPAR. SIGNPOSTR's trial and independent grader copied for a third image set.

Only the additional eight-lesson panel and set selector differ from that comparison.
"""
from signpostr_run import (torch,np,run_board,arrange,duplicate,rewrite,proof,wait_for_mark,
           signal,stamp,board,FEEDBACK,COUNT,N,WAIT,QUIET,fingerprint,TRIALS)
from wingspar_world import select,EXTRA

TESTS=(("old","crowd"),("new","crowd"))+tuple(("fresh",s)for s in (*TRIALS,"eight"))


def trial(net,hand,mode,split):
    scene=mode if mode in EXTRA else "single"
    world=select(scene,split)
    pos,rounds,end,y,order=world
    n=len(pos)
    s=net.initial(n)
    body=(pos.copy(),np.zeros(n,bool),s)
    waves={}
    card={}
    for j,(icons,loc,targets) in enumerate(rounds):
        name="pick"+str(j)
        body,view=run_board(net,hand,body,icons,loc,name,waves)
        actual=waves[name+"_actual"]
        if j==0:
            for suffix in ("drive","raw"):
                matrix=waves[name+"_"+suffix]
                assert np.array_equal(matrix[:,::2],matrix[:,1::2])
            assert np.array_equal(actual[::2],actual[1::2])
            assert not waves[name+"_q"].any()
        # Outcomes are computed only *after* the learner's action.
        success=(actual==targets)
        mark=FEEDBACK[(success^(mode=="opposite")).astype(int)].copy()
        mark[actual<0]=0
        if mode=="missing":
            mark.fill(0)
        span=WAIT if mode=="delay" else QUIET
        before=proof(body[-1])
        body=wait_for_mark(net,hand,body,span)
        assert before==proof(body[-1])
        body,evidence=signal(net,hand,body,mark)
        card[name]=dict(**view,feedback=evidence,wait=span)
    x,down,s=body
    alternate=rewrite(s,mode)
    assert torch.equal(alternate.held,s.held) and torch.equal(alternate.eligibility,s.eligibility)
    if mode in ("sham","restart"):
        assert proof(s)==proof(alternate)
    for k in (0,1):
        name="again"+str(k)
        t=arrange(rounds[0][0],order^k)
        old=proof(alternate)
        branch=x.copy(),down.copy(),duplicate(alternate)
        _,card[name]=run_board(net,hand,branch,t,end,name,waves)
        assert old==proof(alternate)
    return waves,dict(deck=scene,scene=fingerprint(world),memory=proof(s),continued=proof(alternate),
                      cards=card)

def score(kind,bundle,wave,split):
    scene=kind if kind in EXTRA else "single"
    initial,cards,last,truth,order=world=select(scene,split)
    assert bundle["scene"]==fingerprint(world)
    stages={}
    x=initial
    valid=np.ones(N,bool)
    for j,(drawings,loc,y) in enumerate(cards):
        code="pick"+str(j)
        d=bundle["cards"][code]
        x,h=board(d,wave,x,drawings,loc,y,code)
        if not j:
            for k in ("drive","raw"):
                path=wave[code+"_"+k]
                assert np.array_equal(path[:,::2],path[:,1::2])
            assert np.array_equal(h["hit"][::2],h["hit"][1::2])
            assert h["preferred"].sum()==COUNT
        valid&=h["valid"]
        mark=FEEDBACK[(h["correct"]^(kind=="opposite")).astype(int)].copy()
        mark[h["hit"]<0]=0
        if kind=="missing":
            mark.fill(0)
        assert d["feedback"]["display"]==stamp(mark) and d["feedback"]["largest"]<=1.00001
        assert d["wait"]==(WAIT if kind=="delay" else QUIET)
        stages[code]=h
    read=[]
    for i in (0,1):
        key="again"+str(i)
        layout=order^i
        icons=arrange(cards[0][0],layout)
        _,h=board(bundle["cards"][key],wave,x,icons,last,truth^layout,key)
        h["donor"]=h["valid"]&(h["hit"]!=h["target"])
        read.append(h)
        stages[key]=h
    side=np.stack([z["choose"] for z in read])
    pair=lambda flag:flag.reshape(COUNT,2).all(1)
    expected=valid&read[0]["correct"]&read[1]["correct"]
    switched=valid&read[0]["donor"]&read[1]["donor"]
    proposed=read[0]["preferred"]&read[1]["preferred"]
    aimed=read[0]["motor"]&read[1]["motor"]
    both=pair(expected)
    donation=pair(switched)
    assert not (both&donation).any()
    stats=dict(groups=COUNT,starts=N,trials=len(stages)*N,initial=int(stages["pick0"]["correct"].sum()),
               acquired=int(valid.sum()),valid_pairs=int(pair(valid).sum()),
               chosen=int(proposed.sum()),choice_groups=int(pair(proposed).sum()),
               preserved=int((side[0]!=side[1]).sum()),executed=int(aimed.sum()),
               same=int(read[0]["correct"].sum()),reversed=int(read[1]["correct"].sum()),
               individuals=int(expected.sum()),complete=int(both.sum()),adoption=int(donation.sum()),
               held=int(sum(r["held"].sum() for r in stages.values())),
               off=int(sum(r["quiet"].sum() for r in stages.values())),
               extra=int(sum((r["press"]>1).sum() for r in stages.values())),
               out=int(sum(r["stray"].sum() for r in stages.values())),
               unmasked=int(sum(r["prior"].sum() for r in stages.values())),
               mark_drive=sum(u["feedback"]["pre"] for u in bundle["cards"].values() if "feedback" in u))
    pairs=dict(complete=both,adoption=donation,eligible=pair(valid),selected=pair(proposed),
              executed=pair(aimed),first=pair(stages["pick0"]["valid"]))
    return stats,stages,pairs
