"""Check QUARRY's exact overlap audit on every incident and reversed-order controls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quarry_mask as mask
from quarry_cases import ITEMS,LESSONS,Lexicon
import quarry_audit as review


def test(home):
    for k in (0,1):
        keys=tuple((item,j)for item in ITEMS for j in range(len(LESSONS[k][item])))
        seen=mask.index(k,keys)
        for item,j,problem,how,result in seen:
            utterance=[" ".join(problem),"Dana "+" ".join(how)," ".join(result)]
            text=". ".join(utterance)+"."
            enemy=ITEMS[(ITEMS.index(item)+1)%len(ITEMS)]
            evidence=mask.overlaps(text,item,k,keys)
            assert evidence["both"]==evidence["complete_lesson"]==1
            assert mask.overlaps(text,enemy,k,keys)["wrong_lesson"]==1
            assert mask.overlaps(". ".join(utterance[::-1])+".",item,k,keys)["complete_lesson"]==0
        print("verified",len(keys),"situations, wrong objects and reversed orders")
    for i in (1,2,3):
        q,z=mask.lessons(i,Lexicon(home,i))
        assert len(q)==36 and len(z)==(528,525,518)[i-1]
        print(i,len(q),len(z),mask.pin((q,z))[:12])
    assert len(review.pair([1,1,1,0]*12))==24
    assert sum(review.pair([1,1,1,0]*12))==12
    assert sum(review.pair([0,1,1,0]*12))==0


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]))
