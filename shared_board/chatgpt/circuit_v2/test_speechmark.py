"""SPEECHMARK. Counterexamples for word-only and polarity-only interpretations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from speechmark_cases import audit,design,cards,VARY,BLOCKS
from speechmark_counts import score,paired,gate,CHANGES,prior


def test():
    assert audit()=="8b18f82f6ae869d39f9bf4f7e51bde8a38ade91db393a096674d48870ed5df99"
    votes={}
    for j in range(len(BLOCKS)):
        for (pos,n),_,_,p,_ in design(j):
            for a in VARY:
                text=cards(j)[a,pos,n]
                y=n%2
                if p and y and "to yourself"in text:y=0
                out=(y,1,1-2*y)
                assert votes.setdefault((j,text),out)==out
    results={v:score(votes,v)for v in VARY}
    assert results["original"][0]["active"]==320 and results["original"][0]["inactive"]==0
    assert results["original"][0]["complete"]==0 and results["plain"][0]["complete"]==40
    changes={(a,b):paired(results[a],results[b])for a,b in CHANGES}
    assert gate(changes)["supports"]==1
    changes["original","explicit"]["unrelated"]=9
    assert gate(changes)["supports"]==0
    assert [r["errors"]for r in prior(1,"linked")]==[133,0,140,0,31,4,8,218]
    print("SPEECHMARK complete swaps, decision controls and two original decks verified")


if __name__=="__main__":test()
