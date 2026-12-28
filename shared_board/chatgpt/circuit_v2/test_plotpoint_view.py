"""Retest the generated PLOTPOINT comparison offline against both full proofs and source scores."""
from pathlib import Path
import sys,json,hashlib,subprocess,re,base64
sys.path.insert(0,str(Path(__file__).resolve().parent))
import plotpoint_view as view

PRE=r"""
class Element {
 constructor(){this.value="";this.options=[];this.children=[];this.textContent="";this.hidden=false;this.checked=false}
 append(c){this.children.push(c)}
 replaceChildren(...nodes){this.children=nodes;this.options=nodes;this.value=nodes.length?nodes[0].value:""}
}
class Option {constructor(label,value){this.label=label;this.value=value}}
const nodes=Object.fromEntries(IDS.map(v=>[v,new Element()]));
const document={getElementById:v=>nodes[v],createElement:k=>new Element()};
nodes.marks.checked=true;
"""

TEST=r"""
function requireValue(condition,context){if(!condition)throw Error(context)}
for(const [i,history]of Object.entries(D)){
 el("seed").value=i;el("seed").onchange();
 requireValue(data()===history&&history.length===48,"start");
 requireValue(Object.keys(modes).length===9,"panels");
 for(const p of Object.keys(modes)){
  el("panel").value=p;el("panel").onchange();
  for(let j=0;j<48;j++){
   el("which").value=String(j);el("which").onchange();
   const v=history[j];
   requireValue(el("story").textContent===v.cues[p].join("\n")&&el("account").textContent===v.account,"prompt");
   requireValue(el("cue").textContent.endsWith(v.follow)&&el("expect").textContent.endsWith(v.other[2]),"later");
   for(const [flag,id]of [[2,"swap"],[1,"goal"]]){
    el(id).onclick();
    requireValue(selected()===(j^flag)&&el("account").textContent===v.account,"wrong history");
    requireValue(el("story").textContent===history[j^flag].cues[p].join("\n"),"opposite");
    el(id).onclick();
   }
   el("prev").onclick();requireValue(selected()===(j+47)%48,"previous");el("next").onclick();
   requireValue(selected()===j,"next");
   for(const see of [false,true]){
    el("control").checked=see;el("control").onchange();
    const sequence=see?[0,1,2]:[0,2];
    for(const marks of [false,true]){
     el("marks").checked=marks;el("marks").onchange();
     requireValue(el("cards").children.length===sequence.length,"count");
     requireValue(el("expect").hidden!==marks&&el("numbers").hidden!==marks,"spoiler");
     for(const [index,slot]of sequence.entries()){
      const [head,story,more,post,note]=el("cards").children[index].children;
      const val=v.studies[slot][p];
      requireValue(head.children[0].textContent===["Original","Offset","Branch"][slot],"order");
      requireValue(head.children[1].hidden!==marks&&note.hidden!==marks,"score display");
      requireValue((head.children[1].textContent==="Passed")===Boolean(val.ok),"false pass");
      requireValue(story.textContent===(val.words||"[Silent]"),"words");
      requireValue(post.textContent.endsWith(val.after||"[Silent]"),"answer");
      requireValue(more.hidden===!val.before.some(Boolean),"prefix");
     }
    }
   }
  }
  for(const [id,sign]of [["gain",1],["loss",-1]]){
    const eligible=history.map((v,j)=>v.studies[2][p].ok-v.studies[0][p].ok===sign?j:-1).filter(j=>j>=0);
    requireValue(el(id).disabled===(eligible.length===0),"availability");
    const seen=new Set();
    for(let n=0;n<eligible.length;n++){el(id).onclick();seen.add(selected())}
    requireValue(eligible.every(j=>seen.has(j)),"omitted case");
  }
 }
 console.log("PLOTPOINT",i,"verified 48 visits x 9 instructions x 3 writers, all opposing requests, counts and hidden marks");
}
"""


def test(h,name):
    m=re.fullmatch(r"choices-(1|12|123)-([a-f0-9]{12})\.html",name)
    assert m
    view.scores.verify()
    d,s=view.material(h,tuple(map(int,m[1])))
    f=d/name
    assert f==f.resolve()
    raw=f.read_bytes()
    assert raw==view.content(s)and hashlib.sha256(raw).hexdigest()[:12]==m[2]
    head,script=raw.decode().split("<script>")
    body,tail=script.split("</script>")
    assert tail=="</body></html>"and "innerHTML"not in body and "http"not in body
    assert "default-src 'none'"in head
    assert "script-src 'sha256-"+base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()+"'"in head
    ids=re.findall(' id="([a-z0-9]+)"',head)
    assert len(set(ids))==len(ids)
    assert 'id="marks" type="checkbox" checked'in head
    subprocess.run(["node","-"],input=(PRE.replace("IDS",json.dumps(ids))+body+TEST).encode(),
                   check=True,timeout=75)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]),sys.argv[2])
