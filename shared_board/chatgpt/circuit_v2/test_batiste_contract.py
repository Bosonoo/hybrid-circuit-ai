"""BATISTE and SKEIN. Non-scoring CPU fixture, never invokes a learned writer."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import batiste_run as run
import batiste_report as report
import batiste_counts as cnt
import skein_run as test
import skein_report as score
from batiste_run import b,cell,torch,freeze,SHORTER
from loom_cell import Surface,Floor
from farthread_cell import Insert,Extra


class ToyFloor(Floor):
    def evidence(self,m,q,r):
        return q[:,:r.shape[1]]


class Silent:
    def __init__(self,home,branch=False):
        self.lex=b.Lexicon(home,1)
        self.surface=Surface(torch.randn(4096,640),self.lex.ids,True)
        self.allowed=torch.tensor(self.lex.legal)
        floor=ToyFloor("joint",self.surface.book)
        if branch:floor=Insert(floor,Extra("long"))
        self.net=SimpleNamespace(floor=floor,relay=SimpleNamespace(book=self.surface.book))

    def say(self,lines,previous=None,limit=SHORTER):
        assert limit==32 and len(lines)==12
        bank=previous[1]if previous is not None else self.net.floor.initial(12)
        x=self.surface.lines(lines)
        updated,(sig,mode),(_,_,q)=cell.contact(self.net.floor,bank,x)
        # Generic empty output. The mark depends on input focus, not retrieval.
        rec=dict(tape=dict(ids=[[3]]*12,bad=[0]*12),attempt=[[3]]*12,routes=[[0]]*12,
                 signals=freeze(sig),input=freeze(q),bank=freeze(updated),
                 drive=freeze(sig[:,:5]),marker=freeze(x[0]),ties=[0]*12)
        return rec,(mode,updated)


@torch.no_grad()
def check(home):
    torch.set_num_threads(1)
    torch.manual_seed(45070)
    talk=Silent(home,True)
    deck=b.deck(talk.lex)
    desc=run.visit(talk,home,1,False,lambda:None)
    assert desc==run.visit(talk,home,1,True,lambda:None)
    intended=[]; fits=[]
    for arm in b.ARMS:
        intended.extend(report.rows(home,1,arm,dict(logs=desc)))
        fits.append(dict(seed=1,arm=arm,model="stub",exam="stub",replay="stub",ticks=6,writer="stub",
                         cases=run.DECK,prompts=run.QUESTIONS,read="stub",mask="stub",
                         parameters=52605371+8576*int(arm in ("both","wide"))+580*int(arm in ("both","carry"))))
    y=cnt.check(dict(runs=fits,visits=intended))
    assert all(not r["pass_all"] for r in y["gates"])
    assert all(r["cancel"]==r["n"]and not r["pick"]for r in y["summary"])
    talk.net.floor=test.Point(talk.net.floor)
    probe=test.measure(talk,False,desc,lambda:None)
    assert probe==test.measure(talk,True,desc,lambda:None)
    base=intended[-96:]
    for n,r in enumerate(base):
        j,k=divmod(n,4)
        a=probe[str(j-j%12+k)]
        for mode in test.ARMS:
            z=score.score(1,mode,j,k,a[mode],desc,deck,talk.lex)
            assert z["proof"]==r["free_hash"]and z["cancel"]and not z["complete"]
        assert a["carry"]["addr"]==probe[str(j-j%12+(k^1))]["switch"]["addr"]
        assert a["given"]["addr"]==probe[str(j-j%12+(k^1))]["other"]["addr"]
    print("Fixture only. Both evaluation orders, 384 visits and 480 intervention rows.")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]))
