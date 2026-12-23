"""AIRLOCK. Use the optical menu comparison on the surface it describes."""
from samewindowr_cell import (np,torch,State,Command,wall,held,evidence,advance,
                              locate,header,contact,permission)
from samewindowr_cell import Visitor as Before
class Visitor(Before):
    def __init__(self,hand,revoker):
        self.hand=hand
        self.revoke=revoker
        self.kind=revoker.kind

    def birth(self):
        return State(self.hand.ready(),None,None,0,0,0)

    def tick(self,rgb,s,age=0,arm='both'):
        h=self.hand
        t=s.ticks+1
        b=s.body
        p=s.phase
        if not wall(rgb):
            # Never feed synthetic text or a line boundary during silence.
            # Preserve the activity in the writer. The visual field ages.
            complete=evidence(rgb)
            blank=(s.empty+1 if complete or p in (0,3) else 0)
            good=p in (0,3) or (p==2 and complete)
            shadow=advance(rgb,locate(rgb),b.surface)
            page=b.page._replace(opening=True) if complete else b.page
            b=b._replace(page=page,surface=shadow)
            n=State(b,s.reference,s.permit,0 if good else 4,min(1024,blank),t)
            raw=held(0.)
            return raw._replace(withdraw=not good),n
        if p==0:
            if s.empty<8:
                return held(0.),s._replace(phase=4,ticks=t)
            # Clear consumed routing outputs only on a fresh arrival. The page,
            # random stream, eye, pen memory, slow associations and time remain.
            b=b._replace(choice=-1,first=-1,closed=0,viewed=False)
            s=s._replace(body=b,reference=None,permit=None,phase=1)
            p=1
        if p==4:
            return held(0.)._replace(withdraw=True),s._replace(ticks=t)
        if p==3:
            return held(0.),s._replace(ticks=t)
        menu=p==1
        if menu:
            try:
                r,b=h.move(rgb,b)
            except ValueError as exc:
                if str(exc)!="unsupported word count":
                    raise
                return held(0.)._replace(withdraw=True),s._replace(phase=4,ticks=t)
            if b.closed==5:
                joined=h.join(rgb,b)
                if joined is None:
                    p=4
                else:
                    b=b._replace(page=joined)
                    p=2
            elif b.closed:
                p=3 if b.closed==1 else 4
        else:
            assert p==2
            r,page=h.act(rgb,b.page)
            b=b._replace(page=page,surface=advance(rgb,locate(rgb),b.surface))
            if page.fault or header(rgb)!=1:p=4
        prev=contact.State(s.body,s.reference,s.permit)
        # A transition into a labelled editor has already passed h.join.
        # Files keeps a visible menu. Keep comparing its tab strip.
        # A wrong destination or missing observation leaves the veto live.
        changed=menu and p==2 and header(rgb)==1
        a,image,permit,level=permission(rgb,prev,r,self.kind,self.revoke,age,arm,menu and not changed)
        revoked=level<.5 or p==4
        if revoked:
            p=4
            a=np.zeros_like(r)
        return Command(r,a,bool(revoked),level),State(b,image,permit,p,0,t)
