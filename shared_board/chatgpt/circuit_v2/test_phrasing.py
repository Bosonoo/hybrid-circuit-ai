"""PHRASING. An isolated scoring check. No new outputs or writes in this test."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phrasing_report import q,ARMS,annotate,count,Lexicon,checked,pin
from foundry_cases import pattern


def check(h,i):
    assert q.test()=="a5de2724603fd100117ff9ee56b59f16fce1e3337643e5cf9cf35852714c46c5"
    original,proof,_,_=checked(h/"v2plotpointread28"/("branch"+str(i)))
    # Deliberately put the recorded endpoints into all cells so only the write flag changes
    # the positive score. This is a plumbing test, not a trial of the frozen model.
    record=dict(prior=proof["stamp"],model=original["model"]["model"],deck=q.test(),seed=i)
    data={}
    for k,d in original["data"].items():
        if int(k)<4:continue
        cases={}
        for a in ARMS:
            key="quiet"if a[4:]=="stop"else "reword"if a[3]=="1"else"act"
            cases[a]=d["cases"][key]
        data[k]=dict(opening=d["opening"],before=d["before"],cases=cases)
    lex=Lexicon(h,i)
    for trial in q.deck()[48:]:
        for a in ARMS:
            words=q.build(trial,a)
            assert lex.decode(lex.ids(words))==words
            assert all(len(w)<=16 for w in pattern.findall(words))
    items=list(annotate(i,dict(data=data),lex,original))
    record["items"]=pin(items)
    out=count.total([record],items)
    assert len(items)==1536 and len(out["summary"])==32 and len(out["crosses"])==32
    for r in out["effects"]:
        for k in count.STAGE:
            assert 8*r[k+"_add"]==r[k+"_net"]==8*r[k+"_remove"]
            if r["field"]!="write":assert r[k+"_won"]==r[k+"_lost"]==0
    items[0]["prompt"]=items[1]["account"]
    record["items"]=pin(items)
    try:count.total([record],items)
    except AssertionError:pass
    else:raise AssertionError("missed a prompt mismatch")
    print("PHRASING synthetic recount, codebook and negative control verified",i)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for n in sys.argv[2:]:check(Path(sys.argv[1]),int(n))
