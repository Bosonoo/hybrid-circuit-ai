"""Exhaust all possible eight-reply patterns and check the indexing independently."""
import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnglass as t


def validate():
    a,b="A","B"
    # Indexed directly by assignment, order, and queried person.
    people="AAAABBBB"
    first="AABBBBAA"
    named="ABABBABA"
    reverse=lambda x:x.translate(str.maketrans("AB","BA"))
    rules={"A"*8:"always_a","B"*8:"always_b",people:"speaker_only",reverse(people):"friend_only",
           first:"first_only",reverse(first):"last_only",named:"right",reverse(named):"reversed"}
    count=0
    for reply in itertools.product("AB?",repeat=8):
        r="".join(reply)
        y=[dict(A=1,B=-1).get(x,0)for x in reply]
        kind,n,e,p,z=t.analyse(y)
        assert kind==rules.get(r,"missing"if"?"in r else"mixed")
        assert n==8-r.count("?")
        assert e==sum(r[j]==r[j+1]!="?"for j in range(0,8,2))
        assert p==sum(r[j:j+2]==named[j:j+2]for j in range(0,8,2))
        for j,col in ((0,"A"*8),(1,people),(3,first),(5,named)):
            assert z[j]==sum(1 if v==c else 0 if v=="?" else -1 for v,c in zip(r,col))
        for j,(p1,p2,p3)in enumerate(t.BITS):
            assert 8*y[j]==sum(l*k for l,k in zip(t.basis(p1,p2,p3),z))
        count+=1
    assert count==6561
    # Test the actual deck and lexical response relabelling with names unseen by the examiner.
    for mode in ("owner","friend","earlier","later","correct","other","stable"):
        rows={}
        for case,r in enumerate(t.DECK):
            one,two=r["own"],r["rival"]
            sentence=r["lines"][1]
            # Read the order from the rendered fact sentences, not the authored order flag.
            first,second=sorted((one,two),key=lambda c:sentence.index(" "+c+".")if" "+c+"."in sentence else sentence.index(" "+c+" best."))
            assert (first==two)==bool(r["order"])
            for delay in (0,1):
                for ask in ("owner","other"):
                    desired=one if ask=="owner"else two
                    word=dict(owner=one,friend=two,earlier=first,later=second,correct=desired,
                              other=two if desired==one else one,stable=min(one,two))[mode]
                    rows[case,delay,ask]=int(word==two)
        values=t.groups(rows)
        hit,e=t.totals(("unit",1,"base","test"),values)
        field=dict(owner="speaker_only",friend="friend_only",earlier="first_only",later="last_only",
                   correct="right",other="reversed",stable="lexical")[mode]
        assert hit[field]==96 and hit["stable_sets"]==(24 if mode=="stable"else 0)
    print("TURNGLASS",count,"answer patterns and seven whole-deck refusal-free policies checked")
    t.verify(t.build())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    validate()
