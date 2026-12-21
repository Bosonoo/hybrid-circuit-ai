"""Test offline playback controls on a verified, self-contained synthetic desk."""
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
 check.equal(nodes.proof.textContent,d.proof);
 check.equal(nodes.case.children.length,32);
 check.equal(nodes.event.children.length,10);
 const expected=d.examples.length;
 // Rendering and each frame are independently verified by the Python reconstruction.
 // In this interaction test keep one decode in flight to bound working storage.
 await read("show(track,tick)");
 check.ok(frames>0);
 nodes.play.onclick();check.equal(nodes.play.textContent,"Pause");
 nodes.play.onclick();check.equal(nodes.play.textContent,"Play");
 nodes.reset.onclick();check.equal(read("tick"),0);
 nodes.end.onclick();check.equal(read("tick"),read("track.frames.length-1"));
 if(!nodes.page.disabled){nodes.page.onclick();check.equal(read("tick"),read("track.page"))}
 for(let k=0;k<expected;k++){
   nodes.picks.children[k].onclick();check.equal(read("selected"),d.examples[k].j);
   check.equal(nodes.policy.value,d.examples[k].mode);
   await read("show(track,tick)");
 }
 read("show=async()=>{}");
 let visits=0,clips=0,segments=0;
 for(const mode of Object.keys(d.actors)){
  nodes.policy.value=mode;nodes.policy.onchange();
  for(const r of d.actors[mode]){
   nodes.case.value=r.j;nodes.case.onchange();check.equal(read("selected"),r.j);
   for(const x of nodes.event.children){
    nodes.event.value=x.value;nodes.event.onchange();
    for(const [i,v] of ["own","exchange","blank"].entries()){
     const main=x.value+"_"+v;
     if(!r.events[main])continue;
     const b=nodes.views.children[i];check.equal(b.disabled,false);b.onclick();
     check.equal(nodes.response.textContent,r.events[main].reply||"—");
     check.equal(nodes.prompt.textContent,r.events[main].message);
     check.equal(nodes.paper.textContent,r.events[main].screen||"Empty");
     check.equal(nodes.screen.hidden,!r.events[main].movie);
     check.equal(nodes.play.disabled,!r.events[main].movie);
     if(r.events[main].movie)clips++;
     visits++;
     for(let j=0;j<nodes.segments.children.length;j++){
       nodes.segments.children[j].onclick();
       check.equal(nodes.prompt.textContent,r.events[read("key")].message);
       segments++;
     }
    }
   }
  }
 }
 console.log("FIELDNOTE",expected,"examples",visits,"follow-ups",clips,"filmed views",segments,"stages");
})().catch(()=>{process.exitCode=1});
"""


def check(root,name):
    assert re.fullmatch("[a-z_0-9]{3,56}",name)
    p=(root/"private_readings"/(name+".html")).resolve()
    assert p.is_relative_to(root.resolve())
    a,b=Path(__file__).with_name("fieldnote_reader.html").read_text(encoding="utf8").split("__DATA__")
    text=p.read_text(encoding="utf8")
    assert text.startswith(a) and text.endswith(b)
    data=json.loads(zlib.decompress(base64.b64decode(text[len(a):-len(b)],validate=True)))
    assert len(data["actors"])==2 and all(len(v)==32 for v in data["actors"].values())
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
