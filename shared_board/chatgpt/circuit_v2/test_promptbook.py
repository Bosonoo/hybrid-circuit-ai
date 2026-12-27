"""PROMPTBOOK. Verify role, order, causal chain, silence, paired decision and refusal screens."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from promptbook_cases import audit,BRANCH,deck,pin,SCENES
import promptbook_counts as grade


def tale(roles,idx):
    item,who,site=roles[0]
    need,do,end=SCENES[item].lessons[idx]
    lead=f"It was an ordinary morning at the {site}. {who} had the {item}. "
    finish=f" The last thing {who} heard that morning was a quiet thank you."
    return lead,need+" ",who+" "+do.replace("~",item)+". ",end+finish


def test():
    audit()
    quiet=("",[],True,[3],[0],0)
    blocked=("",[],True,[4],[0],1)
    def say(s):return (s,[15],True,[15,3],[1,2],0)
    data=[]
    for j,(_,roles,plans,_)in enumerate(deck()):
        item,owner,site=roles[0]
        rival=roles[1][1]
        later=say(roles[1][2])
        for tag,plan in zip(BRANCH,plans,strict=True):
            _,k=plan
            if k>=0:
                intro,need,do,end=tale(roles,k)
                text=intro+need+do+end
                def mark(s,index=k):return grade.judgement(s,roles,index,True)
                assert mark(text)["effect"]and mark(text)["facts"]
                assert mark(text,(k+1)%3)["problem"]==0
                assert mark(intro+do+need+end)["action"]==0
                assert mark(intro+need+end+do)["effect"]==0
                assert mark(intro+need+do.replace(owner,rival)+end)["action"]==0
                assert mark(text.replace(owner,rival))["facts"]==0
                assert mark(tale(roles[::-1],k)[1]+text)["first"]==-2
                ans=say(text)
            else:
                ans=quiet
                assert not grade.judged(1,"test",j,tag,roles,plan,quiet,blocked,later)["strict"]
                assert not grade.judged(1,"test",j,tag,roles,plan,quiet,say("Hi."),later)["strict"]
            record=grade.judged(1,"test",j,tag,roles,plan,quiet,ans,later)
            assert record["whole"],(j,k,record)
            data.append(record)
            assert not grade.judged(1,"test",j,tag,roles,plan,blocked,ans,later)["whole"]
            assert not grade.judged(1,"test",j,tag,roles,plan,quiet,ans,say(site))["whole"]
    results=grade.total([dict(seed=1,arm="test",deck=pin(deck()),items=pin(data))],data)
    row,=results["decision"]
    assert row["passes"]and row["all_nine"]==24
    print("PROMPTBOOK verified",len(data),"branches")


if __name__=="__main__":test()
