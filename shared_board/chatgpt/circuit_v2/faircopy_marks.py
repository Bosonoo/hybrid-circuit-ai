"""Masked reader. One row per unique request, expected facts and unedited delivery."""
REVIEWS={
}


def read(i):
    digest,flags=REVIEWS[i]
    data=flags.split()
    assert len(data)%2==0
    results=[]
    for bits,note in zip(data[::2],data[1::2],strict=True):
        assert set(bits)<={"0","1"}and len(bits)==5 and note.isalpha()
        results.append(dict(reason=note,**dict(zip(("need","use","applies","resolves","clear"),map(int,bits),strict=True))))
    return digest,results
