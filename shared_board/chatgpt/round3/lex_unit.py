"""R3LEX. Grading controls and equality with the prior change detector."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import torch
from lex_world import make,STYLES
from lex_report import score,verdict
torch.set_num_threads(1)
for k in STYLES:
 d=make(7731,k,64)
 def item(y,changed):
  q=torch.cat((y[:,:,:1],torch.zeros_like(y[:,:,:1]),y[:,:,1:].clamp_min(0)),2)
  return dict(response=q.tolist(),change=changed.int().tolist(),launched=[1]*len(y))
 pair=torch.arange(64)^1
 neg=torch.arange(64)//2*2
 a=d.targets[neg,:3].clone()
 a[:,0,0]=3
 other=d.swapped_goal[:,1,2:5].ne(d.targets[neg,1,2:5]).any(-1)
 doc=dict(visits=[item(d.targets[:,3*i:3*i+3],d.permanent[:,i%2]) for i in range(3)],
          controls=dict(exchange=item(d.targets[pair,:3],d.permanent[pair,0]),
                        erase=item(a,torch.zeros_like(d.permanent[:,0]))),
          opposite=item(d.swapped_goal,other))
 res,b=score(doc,d,'all')
 pct=lambda p:{k:100*float(x.double().mean()) for k,x in p.items()}
 assert verdict(pct(res),k,pct(b))==[]
 assert res['quartet'].all() and res['returned'].all()
 doc['visits'][0]['response'][0][1][3]=31
 assert score(doc,d,'all')[0]['quartet'].sum()==60
 print(k,'scripted answer and injected fault OK')

from lex_cell import *
from lex_world import make
with torch.no_grad():
 q=make(7731,'practice',12)
 for tag in ('CPE1','GPE1'):
  net=Lex(tag,fitting=True)
  focus,_=build(tag[0]+"D1")
  words=q.events.tokens[:,:,:9,:10].long()
  feature=focus.row(focus.describe(words,q.films))
  new=torch.stack([net.lens.row(words[:,i],q.films[:,i]) for i in range(STAGES)],1)
  print('Feature difference',float((new-feature).abs().max()))
  assert torch.allclose(new,feature,atol=1.e-5)
  base=prefix(net,q)
  proof=fingerprint(numeric(base))
  for i in range(3):
   st,y,r,j,a,b,c=run_three(net,q,restored(base),0,i)
   assert y.shape==(12,3,12) and r.shape==(12,14)
   assert b.all() and torch.isfinite(r).all()
   for k in (5,6):
    st=show(net,q,st,k)[0]
   for k in (1,2):
    st=run_three(net,q,st,k,i)[0]
   assert fingerprint(numeric(base))==proof
  print(tag,'controlled mechanics OK',sum(v[0].numel()*v.element_size() for v in numeric(st)))
