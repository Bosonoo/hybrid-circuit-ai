"""More than one provisional write before the same real line boundary.

All saved values travel in the charge vector. The two leading symbols
belong to the shared question/answer convention. No token ID is used to
name a role or to identify a qualification.
"""
import torch
from torch.nn import functional as F

import defer_after as da
import defer_cell as d
from preface import WIDTH,Spent
from signet import Signet
import thread_memory as t
import trail_memory as z


BASE=WIDTH+t.ROWS
WORD=t.SITES*t.VOCAB
LENS=(2*z.WIRES,z.WIRES,z.WIRES,1,t.ROWS,1,WORD,1)
ADDED=sum(LENS)
COLUMNS=(t.PREVIOUS,t.CONTACTS,t.EXTRA-t.CONTACTS,z.FEATURES,
         t.CONTACTS,z.WIRES,1,1,1,z.FEATURES,1,t.ROWS)
assert sum(COLUMNS)==BASE


def bank(values):
    return values.reshape(-1,t.ROWS,WORD)


def rollback(draft,row,previous,reject):
    # The row selector comes from the learned opening contact.
    take=(row>0) & reject
    return torch.where(take[:,:,None],previous[:,None,:],bank(draft)).flatten(1)


class ReopenCore(Spent):
    scoped=False

    def initial(self,n):
        old=super().initial(n)
        assert old.lkey.shape[1]==BASE
        return old._replace(lkey=F.pad(old.lkey,(0,ADDED)))

    def contact(self,key,now,valid):
        main=key[:,:BASE]
        extra,drive,power=super().contact(main,now,valid)
        parts=torch.cat((main[:,:t.PREVIOUS],extra),1).split(COLUMNS,1)
        (native,committed,aperture,trace,draft,head,spent,early,seen,
         suffix,lit,ask)=parts
        anchor,origin,local,rate,owner,accepted,undo,more=key[:,BASE:].split(LENS,1)
        prev,_,burn,_,_=d.extra(main[:,:da.BASE])
        active=valid[:,None]
        line=now[:,:1]>.5
        # 'burn' follows 0, .2, .36, ... on valid symbols. Retain a copy
        # of the incoming two-symbol marker, before the initial space.
        mark=(burn>.1)&(burn<.3)
        anchor=torch.where(mark,trace[:,:2*z.WIRES],anchor)
        origin=torch.where(mark,head,origin)
        fraction=d.CLOSE*(1.-rate)
        local=local+fraction*(now @ self.code)
        rate=rate+fraction
        close=((now @ self.ending)[:,None]>.5)&(seen>.5)&~line
        claim=aperture.reshape(-1,2,t.ROWS,t.SITES)[:,0,:,0]
        row=(claim>0.).to(now.dtype)
        opens=(row.sum(1,keepdim=True)>0.)&~line
        again=opens&(owner.sum(1,keepdim=True)>0.)
        if self.scoped:
            # A denied provisional edit never reaches the public bank.
            restored=rollback(prev,owner,undo,accepted<.5)
            backup=(bank(restored)*row[:,:,None]).sum(1)
            switched=torch.where(row[:,:,None]>0.,bank(draft),bank(restored)).flatten(1)
            draft=torch.where(again,switched,draft)
            # On the newline, retain earlier accepted edits even if this
            # last one was withdrawn. Use the parent's actual final score.
            final=self.preference(torch.cat((main[:,da.BASE:WIDTH-1],
                                              main[:,d.BASE+t.CONTACTS:d.BASE+t.CONTACTS+z.WIRES]),1))
            back=line&(more>.5)&(final<=0.)
            kept=rollback(prev,owner,undo,torch.ones_like(back))
            committed=torch.where(back,kept,committed)
            draft=torch.where(back,kept,draft)
            undo=torch.where(opens,backup,undo)
        # A later write takes over its own compressed head and suffix.
        # Unused clauses leave the original decision trace intact.
        head=torch.where(again,local,head)
        spent=torch.where(again,rate,spent)
        suffix=torch.where(again,0.,suffix)
        lit=torch.where(again,0.,lit)
        decision=self.preference(torch.cat((suffix,head),1))
        accepted=torch.where(close,(decision>0.).to(now.dtype),accepted)
        owner=torch.where(opens,row,owner)
        more=torch.maximum(more,again.to(now.dtype))
        trace=torch.where(close,F.pad(anchor,(0,z.FEATURES-2*z.WIRES)),trace)
        local=torch.where(close,origin,local)
        rate=torch.where(close,torch.full_like(rate,1.-(1.-d.CLOSE)**2),rate)
        carry=torch.cat((anchor,origin,local,rate,owner,accepted,undo,more),1)
        result=torch.cat((committed,aperture,trace,draft,head,spent,early,seen,
                         suffix,lit,ask,torch.where(line,0.,carry)),1)
        return torch.where(active,result,key[:,t.PREVIOUS:]),drive,power


class ClauseCore(ReopenCore):
    scoped=True


class Reopen(Signet):
    core_type=ReopenCore


class Clause(Signet):
    core_type=ClauseCore


CANDIDATES={"reopen":Reopen,"clause":Clause}
