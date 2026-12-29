"""Exercise every comparison without a browser, account, renderer or device."""
from pathlib import Path
import base64,hashlib,json,sys,re,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import instruction_reader as lab

JS=r"""
const assert=require('node:assert/strict'),vm=require('node:vm')
const text=require('node:fs').readFileSync(0,'utf8')
const mock=()=>({children:[],setAttribute(k,v){this[k]=v},appendChild(c){this.children.push(c)},replaceChildren(){this.children=[]}})
const ids=Object.fromEntries([...text.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],mock()]))
const code=text.match(/<script>([\s\S]*?)<\/script>/)[1]
const doc={getElementById:k=>ids[k],createElement:t=>Object.assign(mock(),{tag:t})}
const data=JSON.parse(atob(code.match(/atob\("([^"]+)"\)/)[1]))
const box=vm.createContext({atob,document:doc})
vm.runInContext(code,box,{timeout:5000})
const field=name=>ids.controls.children.find(x=>x.textContent===name).children[0]
function choose(name,v){const x=field(name);x.value=String(v);x.onchange()}
const current=()=>ids.cards.children
const exact=(p,m)=>assert.equal(p.children[1].children.map(x=>x.textContent).join(''),m)
const open=(i)=>ids.tabs.children[i].onclick()
const order=first=>{if(ids.cue.textContent.includes('first')!==Boolean(first))ids.order.onclick()}
const labels=['Reply','Quiet','First link','Chain']
function marks(cell,v,n){
 assert.equal(cell.textContent,(n===v?'✓  ':'×  ')+labels[v])
 assert.equal(cell.className,'decision '+(n===v?'ok':'bad'))
}
let trials=0,visits=0
for(const [key,z] of Object.entries(data.visits)){
 open(key==='opening'?0:1)
 for(let i=0;i<24;i++){
  choose('Account',i)
  assert.equal(ids.brief.children[1].textContent,z.blocks[i].start)
  for(const [f,q] of Object.entries(z.blocks[i].panels)){
   choose('Contrast',f)
   for(const a of Object.keys(q[0].read)){
    choose('Observer',a)
    for(let r=0;r<2;r++){
     order(r)
     for(let n=0;n<2;n++){
      const v=q[2*r+n],card=current()[n],cols=card.children
      exact(card,v.line)
      marks(cols[2].children[1],v.order,n)
      marks(cols[3].children[1],v.raw?0:1,n)
      assert.equal(cols[4].children[1].textContent,v.sent?v.text:'Silent')
      marks(cols.at(-2).children[1],v.read[a][0],n)
      marks(cols.at(-1).children[1],v.read[a][1],n)
      visits++
     }
    }
   }
  }
 }
}
open(ids.tabs.children.length-1)
const arms=['middlecov','middleproduct','middle','sweepcov','middlelive','middleboth','middlereverse']
let state=0
for(const p of data.read.panels){
 choose('Introduction',p.frame)
 choose('Command words',p.family)
 choose('Other quote',p.kind)
 choose('Punctuation',p.sep)
 choose('Wording',p.swap)
 while(state!==p.op){ids.next.onclick();state=(state+1)%4}
 for(let r=0;r<2;r++){
  order(r)
  for(let n=0;n<2;n++){
   const j=2*r+n,b=current()[n];exact(b,p.lines[j])
   assert.equal(b.children[1].children[r?1:3].tag,'mark')
   for(let k=0;k<arms.length;k++)marks(b.children[k+2].children[1],p.votes[arms[k]][j],n)
   trials++
  }
 }
}
for(const a of arms){
 choose('Score below',a)
 const g=data.read.gates.find(q=>q.arm===a)
 assert.equal(ids.totals.children[0].children[0].textContent,g.fresh+'/120')
}
assert.equal(trials,4608)
assert.equal(visits,Object.keys(data.visits).length*288*4)
if(visits){
 ids.back.onclick();open(1)
 assert.equal(ids.counter.textContent,'1 / 24')
}
console.log('Requests',trials,'x',arms.length,'readouts. Live comparisons',visits)
"""


def check(raw):
    body=raw.decode("utf-8")
    script=re.search(r"<script>(.*?)</script>",body,re.S).group(1)
    assert body.count("<script>")==1 and "innerHTML"not in body
    assert f"script-src 'sha256-{lab.b64(hashlib.sha256(script.encode()).digest())}'"in body
    assert "default-src 'none'"in body and "http:"not in body and "https:"not in body
    assert "<img "not in body
    subprocess.run(["node","-e",JS],input=raw,timeout=50,check=True)


def fixture(i):
    data=lab.payload(None,i,True)
    rows=[]
    for j in range(24):
        panel={}
        for f in lab.STYLES:
            cells=[]
            for n in range(4):
                cells.append(dict(line=f'From "{j}" use "{n}" here.',order=n,raw=n<2,
                    ended=n!=2,changed=int(n==3),sent=n!=1,text=f'<img src="example"> {j} {f} {n}',
                    read={a:[(k+n)%4,k] for k,a in enumerate(lab.visits.ARMS)}))
            panel[f]=cells
        rows.append(dict(name=str(j),opening=dict(sent=False,text=""),start="Sample "+str(j),panels=panel))
    for c in lab.visits.COURSES:
        data["visits"][c]=dict(blocks=rows,proof="example",summary=[dict(arm=a,complete=1,errors=2)
                         for a in ("emitted",*lab.visits.ARMS)])
    return lab.render(data).encode()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)==1:
        check(fixture(1))
    else:
        h=Path(sys.argv[1]);i=int(sys.argv[2]);only=len(sys.argv)==4
        expected=lab.render(lab.payload(h,i,only)).encode()
        p=lab.make(h,i,only)
        assert p.read_bytes()==expected
        check(expected)
