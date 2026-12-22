"""Present only the assigned writing and the actual long request. Synthetic texts remain private."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookclub as bc


def assignment(n):
    panel,_,j=bc.SITES[n]
    request=bc.stories.prompts(panel)[j]
    if panel=="return":
        request=bc.stories.cases(panel)[j]["request"]+" "+request
    return request


def present(h,i,n):
    assert 0<=n<len(bc.SITES)
    _,order,books=bc.locked(h,i)
    print("Assignment",n+1,assignment(n))
    for label,k in zip("ABC",order[n],strict=True):
        print("DRAFT",label)
        print(books[n][k])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    present(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])-1)
