"""Private RIVAL pack alignment audit. Run after creating all six files."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
if __name__=="__main__":
    from books_data import ROOT
    from book_stream import Edition,CODE,ANSWER
    import numpy as np,torch
    torch.set_num_threads(1)
    for i in [1,2,3]:
     data=Edition(ROOT,"cpu",i,parts=(3,2,3),weave=True,rival=True)
     n=0
     for j in [0,1,500,1000,7500,15999,16000,32000]:
      pair,m=data.brief_batch(j,256)
      whole=data.batch(j,256)
      assert torch.equal(pair,whole)
      old=data.competitors(j,256)
      body=pair[-8:,1:]
      assert not ((old!=0)&((body&ANSWER)==0)).any()
      assert not ((old!=0)&((body&CODE)==old)).any()
      n+=int(old.count_nonzero())
      data.rivals.neg_()
      assert torch.equal(whole,data.batch(j,256))
      data.rivals.neg_()
     print('equal',data.mark,i,n)
     del data
