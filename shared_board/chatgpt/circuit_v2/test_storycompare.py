"""Functional offline UI checks via Node. Never executes code from a saved page."""
from pathlib import Path
import base64,sys,re,json,hashlib,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storycompare as view

PRE="""
const nodes={};
function stub(){return {value:"",textContent:"",hidden:false,children:[],
  append(e){this.children.push(e)},replaceChildren(){this.children=[]},setAttribute(k,v){this[k]=v}}}
const document={getElementById:n=>nodes[n]??=stub(),createElement:stub};
document.getElementById("saved").textContent=require("fs").readFileSync(0,"utf8");
"""
AFTER="""
let seen=0;
function check(flag){if(!flag)throw Error('story reader test '+seen)}
for(let i=0;i<writers.length;i++){
 ref("seed").value=String(i);
 for(const k of Object.keys(labels)){
  ref("kind").value=k;ref("kind").onchange();
  check(rich(k)!==ref("arranger").hidden);
  const n=rich(k)?48:12;
  for(let m=0;m<(rich(k)?3:1);m++){
   ref("axis").value=String(m);
   ref("world").value="0";ref("setting").value="0";ref("axis").onchange();
   let allRows=new Set();
   for(let q=0;q<n;q++){
    let jj=indices(k,q%12,m,Math.floor(q/12));
    const a=ref("stories").children;
    check(a.length===2&&ref("total").children.length===4);
    check(ref("position").textContent==="Pair "+(q+1)+" of "+n);
    check(jj[0]!==jj[1]);
    if(rich(k)){
     check((Math.floor(jj[0]/12)^Math.floor(jj[1]/12))===(4>>m));
     check(jj[0]%12===jj[1]%12);
    }
    for(let v=0;v<2;v++){
     allRows.add(jj[v]);
     const s=writers[i].panels[k][jj[v]];
     check(a[v].children[2].textContent===(s.text||"[No text emitted]"));
     check(a[v].children[0].children[1].textContent===s.prompt);
    }
    ref("show").onclick();check(ref("total").hidden&&ref("stories").children[0].children.length===2);
    ref("show").onclick();check(!ref("total").hidden);
    ref("next").onclick();seen++;
   }
   check(allRows.size===2*n);
   check(ref("position").textContent==="Pair 1 of "+n);
   ref("prev").onclick();check(ref("position").textContent==="Pair "+n+" of "+n);
  }
 }
}
console.log("Exercised",seen,"pairs, both drafts and score toggles");
"""


def check(data):
    binary=view.render(data)
    text=binary.decode()
    js=view.HERE.joinpath("storycompare_view.js").read_text(encoding="utf8")
    assert "<script>"+js+"</script>"in text
    assert "'sha256-"+base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()+"'"in text
    payload=text.split('id="saved">')[1].split("</script>")[0]
    assert set(re.findall('ref\\("([a-z]+)"\\)',js))<=set(re.findall(r'id="([a-z]+)"',text))
    assert json.loads(payload)==data
    job=subprocess.run(["node","-e",PRE+js+AFTER],input=payload.encode(),stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE,timeout=35)
    if job.returncode:raise AssertionError("local reader simulation failed")
    print(job.stdout.decode().strip())
    return binary


def fixtures():
    one=dict(prompt="An invented case.",text="a",actor=0,device=1,action=0,event=0,witness=None,
             later=None,ended=1,words=1,owner="A")
    tiny={k:[dict(one,text=str(i)) for i in range(96 if k in view.fc.MODES else 24)]
          for k in ("known","people","items","both",*view.fc.MODES)}
    check([dict(seed=1,pin="demo",panels=tiny)])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fixtures()
    if len(sys.argv)>1:
        assert len(sys.argv)==3
        home,file=map(Path,sys.argv[1:])
        assert file.parent==home==home.resolve() and file.resolve()==file
        assert re.fullmatch(r"story-reader-[a-z0-9-]+\.html",file.name)
        content=file.read_bytes()
        raw=content.decode().split('id="saved">')[1].split("</script>")[0]
        data=json.loads(raw)
        assert content==check(data)
        print("Verified local page",len(data),"writers",content.count(b"joined letters hidden"),"long strings withheld")
