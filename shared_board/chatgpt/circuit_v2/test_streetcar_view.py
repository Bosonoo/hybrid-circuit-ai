"""Exercise the local replay and verify its screen sequence pixel by pixel."""
from pathlib import Path
import sys,json,base64,hashlib,subprocess,struct,zlib,re,math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_view as view
from streetcar_reel import (PLAY,read,sha,path,records,original,SCREEN,BLUE,RED,Recorder,Recorded,
                            digest,world,picture)


def decode(text):
    raw=base64.b64decode(text,validate=True)
    assert raw[:8]==b"\x89PNG\r\n\x1a\n"
    k=8;chunks=[]
    while k<len(raw):
        n,=struct.unpack(">I",raw[k:k+4])
        name=raw[k+4:k+8]
        blob=raw[k+8:k+n+8]
        assert zlib.crc32(name+blob)==struct.unpack(">I",raw[k+8+n:k+12+n])[0]
        k+=12+n
        chunks.append((name,blob))
    assert k==len(raw)and [z[0]for z in chunks]==[b"IHDR",b"IDAT",b"IEND"]
    assert struct.unpack(">IIBBBBB",chunks[0][1])==(800,450,8,2,0,0,0)
    x=np.frombuffer(zlib.decompress(chunks[1][1]),np.uint8).reshape(450,2401)
    assert not x[:,0].any()
    return x[:,1:].reshape(SCREEN).copy()


def screens(q):
    raw=hashlib.sha256()
    seq=q["film"]
    active=None
    for n,v in enumerate(seq):
        assert len(v)==18 and all(math.isfinite(w)for w in v)
        idx,x,y,down=v[:4]
        assert 0<=idx<len(q["pictures"])and 6<=x<=794 and 6<=y<=444
        if idx!=active:
            img=decode(q["pictures"][idx])
            active=idx
        patch=img[y-4:y+5,x-4:x+5]
        old=patch.copy()
        patch[:]=RED if down else BLUE
        raw.update(img)
        patch[:]=old
        dx,dy,pressure,edge=v[6:10]
        assert math.hypot(dx,dy)<=6.0001 and 0<=pressure<=1
        assert edge==(1 if not down and pressure>=.65 else -1 if down and pressure<=.35 else 0)
        if n+1<len(seq):assert seq[n+1][3]==down+edge
    assert q["pixels"]==raw.hexdigest()
    return len(seq)


DOM=r"""
class Element{
 constructor(){this.children=[];this._a={};this.value='';this.textContent=''}
 setAttribute(n,s){this._a[n]=s}
 replaceChildren(){this.children=[]}
 append(v){this.children.push(v)}
 getContext(){return ctxTest}
}
class Option{constructor(text,value){this.text=text;this.value=value}}
let lastImage,lastRect,lastColor;
const ctxTest={drawImage(im,x,y){lastImage=im.src},fillRect(...v){lastRect=v;lastColor=this.fillStyle}};
class Image{set src(s){this.v=s;this.onload()}get src(){return this.v}}
const nodes=Object.fromEntries(IDS.map(s=>[s,new Element()]));
const listeners={},document={getElementById:id=>nodes[id],addEventListener:(n,f)=>listeners[n]=f,createElement:()=>new Element()};
const proof=(b,tag)=>{if(!b)throw Error(tag)};
let pending=null;
function requestAnimationFrame(f){pending=f}
nodes.rate.value="12";
"""
CHECK=r"""
(async()=>{
 proof($("visit").children.length===10,"list");
 $("prev").onclick();proof(index===9,"prev");$("next").onclick();proof(index===0,"next");
 for(let i=0;i<D.visits.length;i++){
  $("visit").value=String(i);$("visit").onchange();
  const w=D.visits[i];
  proof(active===w&&pos===0&&+$("seek").max===w.film.length-1,"chapter");
  proof($("turns").children.length===w.turns.length,"count");
  for(let j=0;j<w.turns.length;j++){
   const t=w.turns[j];
   $("turns").children[j].onclick();
   proof(t.start===pos&&$("owner").textContent===t.heard&&$("trace").textContent===t.action,"jump");
   $("step").onclick();$("back").onclick();proof(t.start===pos,"step");
   $("press").onclick();
   proof(pos===w.film.length-1||w.film[pos][9]===1,"pressure");
   for(const k of [t.start,t.start+t.ticks-1]){
    $("seek").value=String(k);$("seek").oninput();
    await Promise.resolve();await Promise.resolve();
    const v=w.film[k];
    proof(lastRect.join(",")===[v[1]-4,v[2]-4,9,9].join(","),"pointer");
    proof(lastImage==="data:image/png;base64,"+w.pictures[v[0]],"image");
    proof(lastColor===(v[3]?"#bb325a":"#1850a0"),"colour");
    proof($("draft").textContent===t.text.slice(0,v[5]),"visible text");
   }
  }
  $("play").onclick();proof(running&&pos===0,"start");
  pending(origin+201);proof(pos===120,"speed");
  document.hidden=true;listeners.visibilitychange();proof(!running,"pause");document.hidden=false;
  $("rate").onchange();$("play").onclick();pending(origin+1e8);proof(!running&&pos===w.film.length-1,"end");
 }
 proof(cache.size<=12,"memory");
 console.log("Player controls and visible fields checked on",D.visits.length,"visits");
})().catch(e=>{console.error(e.message);process.exitCode=1});
"""


def player(body):
    head=body.decode()
    ids=re.findall(' id="([a-z]+)"',head)
    assert len(ids)==len(set(ids))
    program=head.split("<script>")[1].split("</script>")[0]
    stamp=base64.b64encode(hashlib.sha256(program.encode()).digest()).decode()
    assert ("'sha256-"+stamp+"'")in head
    assert "default-src 'none'"in head and head.count("<script>")==head.count("</script>")==1
    assert not any(x in program for x in ("fetch(","eval(","localStorage","XMLHttpRequest","WebSocket","innerHTML"))
    script="const IDS="+json.dumps(ids)+";\n"+DOM+"\n"+program+"\n"+CHECK
    proc=subprocess.run(["node","-"],input=script.encode(),capture_output=True,timeout=170)
    if proc.returncode:raise RuntimeError(proc.stderr[-440:].decode(errors="replace"))
    print(proc.stdout.decode().strip())


def synthetic():
    # Test the observer even when no accepted model pack is present.
    card=dict(face=0,delay=0,scene=120,phrase="",drop=False,cancel=False,scatter=True)
    pix=np.zeros((2,95,16,8),np.uint8)
    stage=Recorded(pix,card,"Hello.")
    log=Recorded.log=Recorder()
    try:
        for t in range(150):
            image=stage.frame()
            assert image.dtype==np.uint8
            stage.step(np.array([0.,0.,.99 if t%8==6 else 0.]))
    finally:Recorded.log=None
    q=dict(film=log.film,pictures=log.backgrounds,pixels=log.ref.hexdigest())
    assert screens(q)==150
    trial=dict(**q,receipt="a",visit=0,turns=[dict(start=0,ticks=150,action="b",heard="Hello.",text="",
                send="",passage=0,replay=0,bad=0,failure="quiet")])
    fake=dict(seed=1,score={},pack="c",visits=[trial]*10)
    player(view.html(fake))


def check(h,i,name):
    d=path(h,i)
    assert re.fullmatch(f"hand-{i}-[0-9a-f]{{12}}[.]html",name)
    out=d/name
    assert out==out.resolve()and digest(out.read_bytes())[:12]==name[-17:-5]
    data=view.archive(h,i)
    content=view.html(data)
    assert content==out.read_bytes()
    book=records(h,i)
    total=0
    for (p,j),q in zip(PLAY,data["visits"],strict=True):
        live_data=original(h,i,p,j,book[p,j])
        total+=screens(q)
        for k,(meta,u)in enumerate(zip(q["turns"],live_data["turns"],strict=True)):
            assert all(meta[f]==u[f]for f in meta.keys()&u.keys())
            start=meta["start"]
            frames=q["film"][start:start+meta["ticks"]]
            assert all(v[4]==k+1 and 0<=v[5]<=v[16]<=len(meta["text"])for v in frames)
            assert sum(v[9]==1 for v in frames)==meta["press"]
            assert frames[-1][12]==meta["applied"]and frames[-1][15]==meta["submit"]
            assert u["up"]and (not u["submit"]or meta["send"]==meta["text"])
        assert len(q["film"])==sum(r["ticks"]for r in q["turns"])+(len(q["turns"])-1)*world.GAP
    player(content)
    print("Recorded frames checked",total,"bytes",len(content),"SHA-256",sha(out))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)==1:synthetic()
    else:check(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
