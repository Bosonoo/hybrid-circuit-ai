"""In-memory front end for offline words. No raw wave file ever written."""
import base64,hashlib,io,json,os,shutil,subprocess,sys,wave
from pathlib import Path
import numpy as np

WORDS="Ada Ben Cal Dan Eve Fay Gus Hal Ivy bell drum horn lamp torch candle pen chalk pencil sound light mark wait has need".split()
HERE=Path(__file__).resolve().parent
VOICE=HERE/"accent_words.ps1"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def currents(samples,rate):
    # Supplied word windows, compressed to three ticks. No transcript inferred.
    assert samples.ndim==1 and 8000<=rate<=48000 and 0<len(samples)<4*rate
    peak=np.max(np.abs(samples))
    assert peak>.00001
    active=np.flatnonzero(np.abs(samples)>peak*.01)
    size=int(rate*.025)
    shift=int(rate*.010)
    x=np.pad(samples[active[0]:active[-1]+1]/peak,size//2)
    frames=np.lib.stride_tricks.sliding_window_view(x,size)[::shift]
    assert len(frames)>=3
    power=np.abs(np.fft.rfft(frames*np.hanning(size),n=1024,axis=1))**2
    freq=np.fft.rfftfreq(1024,d=1/rate)
    edges=np.geomspace(80,min(7600,.49*rate),17)
    bands=np.stack([power[:,(freq>=a)&(freq<b)].sum(1)for a,b in zip(edges,edges[1:])],1)
    base=np.log1p(bands)
    scale=base.max()
    assert np.isfinite(base).all() and scale>0
    return np.stack([block.mean(0)/scale for block in np.array_split(base,3)]).astype("<f4")


def synthesize():
    assert os.name=="nt"
    exe=Path(os.environ["SystemRoot"])/"System32/WindowsPowerShell/v1.0/powershell.exe"
    cmd=[str(exe),"-NoLogo","-NoProfile","-NonInteractive","-File",str(VOICE)]
    raw=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                       creationflags=subprocess.CREATE_NO_WINDOW,timeout=120)
    if raw.returncode!=0:
        raise RuntimeError("Local speech rendering failed. Check installed English desktop voices.")
    bank=np.zeros((2,len(WORDS),3,16),dtype="<f4")
    checks=[]
    for pos,line in enumerate(raw.stdout.splitlines()):
        voice,item,word,tape=line.split()
        v,j=int(voice),int(item)
        assert (v,j)==divmod(pos,len(WORDS))and word.decode("ascii")==WORDS[j]
        with wave.open(io.BytesIO(base64.b64decode(tape,validate=True)))as data:
            rate,n=data.getframerate(),data.getnframes()
            assert data.getnchannels()==1 and data.getsampwidth()==2
            samples=np.frombuffer(data.readframes(n),dtype="<i2").astype(np.float64)/32768.
            assert len(samples)==n
            bank[v,j]=currents(samples,rate)
            checks.append([v,j,n,rate])
    assert len(checks)==len(WORDS)*2
    validate(bank)
    return bank,checks


def validate(bank):
    assert bank.shape==(2,24,3,16)and bank.dtype==np.dtype("<f4")
    assert np.isfinite(bank).all() and bank.min()>=0 and bank.max()<=1
    assert len(set(x.tobytes()for x in bank.reshape(48,-1)))==48


def stamp(bank):
    return hashlib.sha256(bank.tobytes()).hexdigest()


def load(path):
    d=json.loads((path/"features.json").read_bytes())
    assert d["voice"]==sha(VOICE)and d["script"]==sha(Path(__file__))
    bank=np.load(path/"bands.npy",allow_pickle=False)
    validate(bank)
    assert d["stamp"]==stamp(bank)
    return bank


def build(home):
    assert home.resolve()==home==Path(os.environ["CIRCUIT_V2_HOME"])
    assert not any((f/".git").exists()for f in (home,*home.parents))
    assert shutil.disk_usage(home).free>17*2**30
    dest=home/"v2accent"
    assert not dest.exists()
    bank,stats=synthesize()
    again,other=synthesize()
    maximum=float(np.max(np.abs(again-bank)))
    receipt=dict(stamp=stamp(bank),repeat=stamp(again),script=sha(Path(__file__)),voice=sha(VOICE),
                 lengths=stats,repeat_lengths=other,maximum=maximum)
    # Do not select among repeated renderings. Store the first immutable feature fixture.
    dest.mkdir()
    with (dest/"bands.npy").open("xb")as f:np.save(f,bank,allow_pickle=False)
    with (dest/"features.json").open("xb")as f:f.write(json.dumps(receipt,sort_keys=True).encode())
    assert stamp(load(dest))==stamp(bank)
    print("ACCENT",len(stats),"word/voice windows",sorted(set(r[3]for r in stats)),stamp(bank),maximum,stats==other)


def check():
    t=np.arange(12000)/16000
    a=currents(np.sin(2*np.pi*140*t),16000)
    b=currents(np.sin(2*np.pi*3500*t),16000)
    assert a.shape==b.shape==(3,16)and a.mean(0).argmax()<b.mean(0).argmax()
    assert len(set(WORDS))==24 and (HERE/"accent_words.ps1").is_file()
    try:currents(np.zeros(1000),16000)
    except AssertionError:pass
    else:raise AssertionError("accepted silence")
    print("Spectral ordering and silent clip refusal passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==2
    if sys.argv[1]=="check":check()
    else:build(Path(sys.argv[1]))
