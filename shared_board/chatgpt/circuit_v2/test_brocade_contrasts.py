"""Positive and matched null score fixtures. These do not run a neural model."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as g
from brocade_counts import c
assert sys.flags.isolated and not sys.flags.optimize
def out(s):
 return s,[14]if s else [],True,([14,3]if s else [3]),([2,1]if s else [1]),0
rows=[]
earlier=[]
ref=g.reference(1)
for name in c.PANELS:
 deck=c.exam(1,name)
 for j,(pre,ask,roles,_,_) in enumerate(deck):
  r=roles[0]
  story=c.text(c.prose.tale(random.Random(1),r[0]),r)
  sentences={'holder':r[1],'place':r[2],'note':c.text(c.NOTES[0],r),'story':story,'stop':'','follow':roles[1][2]}
  for mode in ('normal','cut','exchange','sham','first')if name in ('familiar','values')else ('normal',):
   row=g.itemize(1,'coupled',name,mode,j,roles,deck[j^(4 if name=='updates'else 2)][2],[out('')for _ in pre],
                 {z:out(y)for z,y in sentences.items()},ref)
   assert row['story']==int(name!='goal') and row['all_ok']==row['story']
   rows.append(row)
for i in range(192):earlier.append(dict(seed=1,kind="marker",arm='coupled',j=i,former=1,now=1,unsafe=0,previous_unsafe=0,blocked=0))
r=dict(seed=1,arm='coupled',base='',first='',floor='',decks='',course='',encoded='',lessons=0,trainable=0,parameters=0)
table=dict(visits=rows+[dict(x,arm='detached')for x in rows],earlier=earlier+[dict(x,arm='detached')for x in earlier],runs=[r,dict(r,arm='detached')])
result=g.compare(table)
assert len(result['decision'])==5 and not any(x['benefit']for x in result['decision'])
print('All matched arms, old controls, donor and goal checks',len(table['visits']))
