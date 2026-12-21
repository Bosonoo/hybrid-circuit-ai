"""Verify the private INKWELL controls against every supplied route."""
import argparse
import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
import zlib

JS=r"""
const fs=require("node:fs"),vm=require("node:vm"),check=require("node:assert/strict");
function element(){
 return {textContent:"",disabled:false,hidden:false,children:[],value:"",
  append(...x){this.children.push(...x)},add(x){this.append(x)},
  setAttribute(a,b){this[a]=b},replaceChildren(){this.children=[]},
  getContext(){return {putImageData(data){check.equal(data.length,1440000)},fillRect(){}}}}
}
const tpl=fs.readFileSync(process.argv[2],"utf8");
const nodes=Object.fromEntries(Array.from(tpl.matchAll(/ id="([A-Za-z]+)"/g),m=>[m[1],element()]));
const document={getElementById(x){check.ok(x in nodes);return nodes[x]},createElement:element};
let frames=0;
class ImageData{constructor(pixels,x,y){this.length=pixels.length;check.equal(x,800);check.equal(y,450);frames++}}
const context={document,console,atob,Blob,Response,DecompressionStream,TextDecoder,ImageData,
 Option:function(name,id){this.value=id;this.text=name},performance,
 requestAnimationFrame(){return 1},cancelAnimationFrame(){}};
const html=tpl.split("<script>")[1].split("</script>")[0];
const runtime=html.replace("init().catch(loadError);","globalThis.ready=init();");
check.notEqual(runtime,html);
vm.createContext(context);
vm.runInContext(runtime,context);
const read=expr=>vm.runInContext(expr,context);
(async()=>{
 await context.ready;
 const d=read("data");
 check.ok(d.panels.length>=3);
 check.equal(nodes.policy.children.length,d.panels.length);
 check.equal(nodes.case.children.length,24);
 check.equal(nodes.event.children.length,5);
 check.equal(nodes.response.textContent,"Max the librarian found a spoon under the stairs.");
 check.equal(nodes.paper.textContent,"Max");
 check.equal(nodes.views.children.length,4);
 check.ok(!nodes.page.disabled);
 await read("show(track,tick)");
 check.ok(frames>0);
 nodes.play.onclick();check.equal(nodes.play.textContent,"Pause");
 nodes.play.onclick();check.equal(nodes.play.textContent,"Play");
 nodes.page.onclick();check.equal(read("tick"),read("track.page"));
 nodes.reset.onclick();check.equal(read("tick"),0);
 nodes.end.onclick();check.equal(read("tick"),read("track.frames.length")-1);
 nodes.views.children[1].onclick();
 check.ok(nodes.response.textContent.startsWith("Amy"));
 check.equal(nodes.page.disabled,true);
 nodes.views.children[2].onclick();
 check.ok(nodes.response.textContent.startsWith("Amy"));
 nodes.views.children[3].onclick();
 check.ok(nodes.response.textContent.startsWith("Jules"));
 check.equal(nodes.paper.textContent,"Jules");
 await read("show(track,tick)");
 read("skip = function(j){tick=j}");
 let count=0,visits=0,films=0,total=0;
 for(let i=0;i<d.panels.length;i++){
  const t=d.panels[i];
  nodes.policy.value=String(i);nodes.policy.onchange();
  check.equal(nodes.proof.textContent,t.proof);
  check.equal(nodes.picks.children.length,t.picks.length);
  check.equal(nodes.caseList.children.length,24);
  for(const q of [...nodes.picks.children]){
   q.onclick();check.ok(read("track!==null"))
  }
  for(let j=0;j<t.rows.length;j++){
   const r=t.rows[j];
   nodes.case.value=String(j);nodes.case.onchange();
   check.equal(read("selected"),j);
   check.equal(nodes.opening.textContent,r.events.intro.reply||"No typed opening");
   for(const option of nodes.event.children){
    const name=option.value;
    if(option.disabled){
     check.ok(!r.events[name]&&!r.events[name+"_own"]);continue
    }
    nodes.event.value=name;nodes.event.onchange();
    const variants=["write","read"].includes(name)?["own","deny","blank","swap"]:[""];
    for(let n=0;n<variants.length;n++){
     const v=variants[n],id=v?name+"_"+v:name;
     if(v){check.ok(!nodes.views.children[n].disabled);nodes.views.children[n].onclick()}
     const e=r.events[id];
     check.equal(nodes.prompt.textContent,e.stimulus);
     check.equal(nodes.response.textContent,e.reply||"—");
     check.equal(read("key"),id);
     check.equal(!nodes.screen.hidden,!!e.movie);
     check.equal(!nodes.page.disabled,!!e.movie&&e.movie.page>0);
     check.equal(nodes.paper.textContent,e.document||"Empty");
     if(e.movie){films++;total+=e.movie.frames.length}
     visits++;
     const trail=read("chain()");
     check.equal(trail.length,nodes.segments.children.length);
     for(const step of [...nodes.segments.children]){
      step.onclick();check.equal(nodes.prompt.textContent,r.events[read("key")].stimulus)
     }
    }
   }
   count++;
  }
 }
 check.equal(films,d.clips);check.equal(total,d.frames);
 console.log("INKWELL",count,"starts",visits,"routes",films,"clips",total,"frames");
})().catch(()=>{process.exitCode=1});
"""


def check(root,name):
    assert re.fullmatch("[a-z_0-9]{3,56}",name)
    p=(root/"private_readings"/(name+".html")).resolve()
    assert p.is_relative_to(root.resolve())
    a,b=Path(__file__).with_name("inkwell_reader.html").read_text(encoding="utf8").split("__DATA__")
    text=p.read_text(encoding="utf8")
    assert text.startswith(a) and text.endswith(b)
    data=json.loads(zlib.decompress(base64.b64decode(text[len(a):-len(b)],validate=True)))
    assert len(data["panels"])==3*len(data["seeds"]) and all(len(v["rows"])==24 for v in data["panels"])
    node=shutil.which("node")
    if not node:
        raise RuntimeError("Need Node for control checks")
    result=subprocess.run([node,"-",str(p)],input=JS.encode("utf-8"),timeout=180,stderr=subprocess.PIPE)
    if result.returncode:
        raise ValueError("Interaction test failed. Raw messages remain private.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    check(**vars(cli.parse_args()))
