"""Counterfactual training twins and a frozen precursor. No fitting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tacet_train as fit
from tacet_train import cards,torch,prior,ARMS,expected,STAMP,pin,rows
from playroom_cases import Lexicon


def run(home):
    torch.set_num_threads(1)
    for i in (1,2,3):
        lex=Lexicon(home,i)
        assert cards.exam(lex)==STAMP
        assert expected(i,"game")==prior.full.proof(i,"twelve")
        for step in (1,8,16,24,70,352,640):
            def marker(arm):
                u,b,w=cards.pairs(i,step,lex,arm)
                return [pin(u),*(pin(r)for r in b)],w
            ref,w=marker("game")
            for arm in ARMS[1:]:
                copy,width=marker(arm)
                assert width==w
                if step%8==0:
                    d=2*((step//8-1)%2)+1
                    assert [k for k in range(9)if copy[k]!=ref[k]]==[0,d,d+1]
                else:assert copy==ref
                assert prior.full.teach.q.training is cards.q.training
        assert len(set(expected(i,a)[0]for a in ARMS))==3
        for p in cards.MORE:
            assert cards.play(p)[1]["role"]==cards.play("direct")[1]["role"]
        print("TACET",i,"matched controls and blanks",flush=True)
    r=fit.snapshot(home,1,"game")
    assert r["tape"][0]["j"]==1 and r["cfg"]["adjust"]==49805009
    assert tuple(prior.snapshot(home,1,"full",1)["cfg"]["practice"])==expected(1,"game")
    print("TACET control",r["mark"]["model"][:12])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]))
