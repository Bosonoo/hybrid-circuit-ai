"""Check KEYSTONE's exact overlap audit on every incident and reversed-order controls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keystone_mask as mask
from quarry_cases import ITEMS,LESSONS,Lexicon
import keystone_audit as review


def test(home):
    for k in (0,):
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
        q,=mask.lessons(i,Lexicon(home,i))
        assert len(q)==36
        print(i,len(q),mask.pin(q)[:12])
        term="A group of young dancers kept losing the beat."
        first=mask.placement("At the gate. Lee had the drum. "+term,"drum","Lee","lamp",q)
        last=mask.placement("At the gate. "+term+" Lee had the drum.","drum","Lee","lamp",q)
        assert first["intro"]==first["stated"]==first["fitted"]==last["fitted"]==1
        assert not last["intro"]and not last["stated"]and last["account"]==3
        assert not first["wrong_intro"]and first["first"]==first["account"]==2
    assert len(review.pair([1,1,1,0]*12))==24
    assert sum(review.pair([1,1,1,0]*12))==12
    assert sum(review.pair([0,1,1,0]*12))==0


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]))
