from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import underliner_run as u


def smoke():
    assert u.c.lock()==u.LOCK
    x,y=[u.c.lesson(k) for k in ("within","across")]
    assert len(x)==len(y)==1536
    assert u.c.words(x)==u.c.words(y)
    assert all(u.c.old.labels(row)==u.c.old.labels(other) for row,other in zip(x,y))
    assert sum(p["owner"]!=q["owner"] or p["page"]!=q["page"] for p,q in zip(x,y))==768
    a=[[1]*6 for _ in range(128)]
    b=[row[:] for row in a]
    a[0][2]=0
    b[3][0]=0
    assert sum(u.both(dict(exact=a),dict(exact=b)))==62
    print("UNDERLINER 384 altered pairs, labels held at the same locations",u.LOCK)


if __name__=="__main__":
    smoke()
