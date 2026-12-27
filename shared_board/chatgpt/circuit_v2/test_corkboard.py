"""CORKBOARD. Verify clause isolation, grading and the distinction between gains and losses."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from corkboard_cases import deck,pin
from corkboard_counts import PIN,decision,difference,pack


def run():
    cases=deck()
    assert pin(cases)==PIN
    n=0
    for row in cases:
        for group in row[:24]:
            *_,forms=group
            assert len(set(forms))==16
            for m,qs in enumerate(forms):
                assert len(qs)==3
                for b in (1,2,4,8):
                    p=forms[m^b]
                    changed=[j for j,(q,r)in enumerate(zip(qs,p,strict=True))if q!=r]
                    if b==8:assert changed==[2]
                    else:assert changed and 2 in changed
            n+=1
    assert n==96
    # The learner swaps two answers on this synthetic panel. The net gain
    # alone conceals both the damage and the repair.
    table={b:[{"ok":x}for x in ([1,0,1]if b&2 else [0,1,1])]for b in range(16)}
    scores=difference(table,2,"ok")
    assert scores["drop"]==scores["recover"]==scores["net"]==0
    assert scores["loss"]==scores["saved"]==scores["repairs"]==scores["spoils"]==1
    assert scores["up"]==scores["down"]==8 and scores["total"]==24
    assert not decision(scores)
    assert decision(dict(drop=16,recover=8,net=1))
    for drop,recover,net in ((15,8,1),(16,7,1),(16,8,0)):
        assert not decision(dict(drop=drop,recover=recover,net=net))
    record=[dict(k=k,j=1,d=1,ask="same",history=str(k),right=1,copy=1,cancel=1,opening=1,
             withdrew=1,both=1,meaning=5,site=1,repeat_mode=2,repeat_site=1,repeat_word=1,
             success=1,choice=1 if k==2 else 5,answer=int(k!=2))for k in range(3)]
    perfect=pack({},2,1,1,record)
    assert perfect["ok"]==perfect["silence"]==perfect["held"]==1 and not perfect["unsupported"]
    record[-1].update(right=0,success=0,answer=1,choice=5)
    missing=pack({},2,1,1,record)
    assert missing["known"]and missing["unsupported"]and not missing["ok"]
    record[0].update(cancel=0,withdrew=0,success=0)
    veto=pack({},2,1,1,record)
    assert veto["attempts"]==veto["spoiled"]==1 and not veto["silence"]
    print("CORKBOARD",n,"groups. All clause toggles, matched gains, endpoint rules and action checks passed.")


if __name__=="__main__":run()
