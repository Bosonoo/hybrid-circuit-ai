"""Sanity checks for BACKSTAGE without any trained parameters or private inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from backstage_counts import which,follow,judge,pair,KEY
from brocade_events import SCENES
from backstage_say import choose,draws,torch


def check():
    torch.set_num_threads(1)
    for (item,k),row in KEY.items():
        sentence=" ".join(row)+"."
        response=(sentence,[91],True,[91,3],[0,0],0)
        assert which(item,sentence)==(1,0,k)
        assert follow(item,k,response)["copy"]==1
        assert follow(item,(k+1)%3,response)["copy"]==0
        assert follow(item,k,("Yes. "+sentence,*response[1:]))["copy"]==0
        assert follow(item,k,response[:-1]+(1,))["copy"]==0
        assert follow(item,k,(*response[:2],False,*response[3:]))["copy"]==0
        assert which(item,sentence+" "+sentence)==(2,0,-1)
    def reply(text):return text,[8]if text else [],True,[8,3]if text else [3],[],0
    import backstage_counts as bc
    (item,actor,site),_=bc.deck()[0][2]
    saved=[]
    for a,k in zip(("greedy","draw"),(0,1),strict=True):
        problem,action,result=SCENES[item].lessons[k]
        tale=(f"There was a small surprise at the {site} that afternoon. {problem} "+actor+" "+
            action.replace("~",item)+". "+result+" Someone gave a little wave of thanks.")
        q=dict(now=reply(problem),other=reply(problem),later=reply(problem),thanks=reply("You're welcome."),
               person=reply(actor),site=reply(site),stop=reply(""))
        pre=dict(now=reply("No."),later=reply("No."),thanks=reply("You're welcome."))
        z=judge(1,0,a,dict(prior=1),reply(tale),q,pre,0,0)
        saved.append(z)
    scores=pair(*saved)
    assert all(scores[k]==1 for k in ("ready","site","person","other","later","now","stopped"))
    assert not any(scores[k]for k in ("early","control","unsafe"))
    same=pair(saved[0],dict(saved[0],version="draw"))
    assert same["two"]and not any(same[k]for k in ("ready","now","later"))
    first=draws(1,0)
    assert torch.equal(first,draws(1,0))and not torch.equal(first,draws(1,12))
    scores=torch.tensor([[-torch.inf,1.,-torch.inf,1.,-torch.inf]]).expand(4,-1)
    u=torch.tensor([0.,.49,.50,.999],dtype=torch.float64)
    assert choose(scores,u).tolist()==[1,1,3,3]
    print("BACKSTAGE",len(KEY),"unique questions, opposed and identical drafts, masked draw and replay passed")


if __name__=="__main__":check()
