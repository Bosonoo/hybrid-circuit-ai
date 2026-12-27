"""UPBEATR. CPU wiring and scoring checks, never a learned writer result."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_batiste_contract import Silent,torch,check
from upbeatr_run import visit,deck,PANELS,SET
from upbeatr_report import test,counts
from upbeatr_cases import extra,probe,pin
from upbeatr_extra import DIGEST


@torch.no_grad()
def fixture(h):
    torch.manual_seed(74)
    torch.set_num_threads(1)
    stub=Silent(h)
    assert pin(extra())==DIGEST
    case=deck(stub.lex)
    assert len(probe(case))==480
    doc=visit(stub,case,False,lambda:None)
    assert doc==visit(stub,case,True,lambda:None)
    data={"models":[],"spoken":[]}
    for a,n in zip(SET,(0,12741,12741,12855),strict=True):
        data["models"].append(dict(seed=1,arm=a,parameters=52605951+n,
                        original="a",base="b",probe="c",deck="d",scripts="e",mask="f"))
        for p in PANELS:
            for j in range(48):
                r=test(stub.lex,1,a,case,doc,j,p)
                assert r["safe"]==r["cancel"]==r["silent"]==1
                assert r["answer"]==r["pair"]==r["complete"]==0
                data["spoken"].append(r)
    z=counts.count(data)
    assert not any(v["eligible"]for v in z["voice"])
    # A mistaken new contact must veto the favourable count at fixed other answers.
    trial=data["spoken"][-1]
    trial.update(raw_negative=1,proposed=1,safe=0)
    z=counts.count(data)
    assert z["voice"][-1]["unsafe_new"]==1 and z["voice"][-1]["meets"]==0
    print("UPBEATR fixture only. Both orders, 768 language pairs and a simulated unsafe proposal.")
    check(h)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fixture(Path(sys.argv[1]))
