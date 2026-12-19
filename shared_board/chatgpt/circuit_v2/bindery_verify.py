"""Replay the count and boundary checks before BINDERY practice."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_stream import Edition,read,ANSWER,CODE
from books_data import ROOT
from book_pack import ALPHABET
from collections import Counter
import json
import torch
import numpy as np

if __name__=="__main__":
    torch.set_num_threads(1)
    for g,n in (("volumes",2),("errands",3)):
     totals=Counter()
     for i in range(n):
      k=f"{g}_{i:03d}"
      x,mark=read(ROOT,k,ALPHABET)
      a=json.loads((ROOT/(k+".json")).read_text())
      st=a['stats']
      tokens=x&CODE
      mask=x&ANSWER
      rows=int(np.count_nonzero(tokens==0))
      assert rows==a['documents']==sum(v for k,v in st.items() if k.startswith('visits_'))
      assert sum(v for k,v in st.items() if k.startswith('targets_'))==np.count_nonzero(mask)
      assert sum(v for k,v in st.items() if k.startswith('contacts_'))==a["tokens"]==len(x)
      assert np.count_nonzero(tokens==7)==2*st['observations']
      assert np.count_nonzero((tokens>=4)&(tokens<=6))==st["actions"]
      assert st['turns']==np.count_nonzero(tokens==2)==np.count_nonzero(tokens==1)
      totals.update(st)
      print(k,a['tokens'],rows,mark,flush=True)
     print(g,{k:v for k,v in totals.items() if not k.startswith(('targets','contacts'))})
    for i in (1,2,3):
     h=Edition(ROOT,"cpu",i,(3,2,3),pad=True,bookmark=True,scrap=True,dispatch=True,bindery=True)
     assert h.shares==(5,3,8)
     b=h.batch(0,256)
     assert b.shape==(16,257) and (b[:,0]==0).all()
     print('mark',i,h.mark,flush=True)
     del h
