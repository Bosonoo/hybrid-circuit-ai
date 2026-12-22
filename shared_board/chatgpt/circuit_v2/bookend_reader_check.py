"""Verify the private BOOKEND controls against every supplied route."""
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
 check.equal(d.panels.length,d.actors.length*d.seeds.length);
 check.equal(nodes.policy.children.length,d.panels.length);
 let count=0,total=0,films=0;
 for(const [i,p] of d.panels.entries()){
  nodes.policy.value=String(i);nodes.policy.onchange();
  check.equal(nodes.case.children.length,p.rows.length);
  for(const [j,r] of p.rows.entries()){
   nodes.case.value=String(j);nodes.case.onchange();
   check.equal(nodes.prompt.textContent,r.question);
   check.equal(nodes.body.textContent,r.body);
   check.equal(nodes.views.children.length,4);
   for(const [n,k] of ["own","deny","blank","other"].entries()){
    const u=r.events[k],q=u.movie;
    nodes.views.children[n].onclick();check.equal(read("mode"),k);
    check.equal(nodes.reply.textContent,u.answer||"No text");
    check.equal(nodes.page.disabled,q.page<0);
    check.equal(q.frames.length,u.status.ticks+1);
    check.equal(read("tick"),0);
    if(q.page>=0){nodes.page.onclick();check.equal(read("tick"),q.page)}
    nodes.end.onclick();check.equal(read("tick"),q.frames.length-1);
    await read("show(track,tick)");
    check.equal(Number(nodes.seek.value),q.frames.length-1);
    nodes.reset.onclick();check.equal(read("tick"),0);
    nodes.play.onclick();check.equal(nodes.play.textContent,"Pause");
    nodes.play.onclick();check.equal(nodes.play.textContent,"Play");
    nodes.seek.value="1";nodes.seek.oninput();check.equal(read("tick"),1);
    await read("show(track,1)");
    check.equal(nodes.app.hidden,false);
    films++;total+=q.frames.length;
   }
   count++;
  }
 }
 check.equal(films,d.clips);check.equal(total,d.frames);
 console.log("BOOKEND",count,"starts",films,"clips",total,"frames");
})().catch(()=>{process.exitCode=1});
"""


def check(root,name):
    assert re.fullmatch("[a-z_0-9]{3,56}",name)
    p=(root/"private_readings"/(name+".html")).resolve()
    assert p.is_relative_to(root.resolve())
    a,b=Path(__file__).with_name("bookend_reader.html").read_text(encoding="utf8").split("__DATA__")
    text=p.read_text(encoding="utf8")
    assert text.startswith(a) and text.endswith(b)
    data=json.loads(zlib.decompress(base64.b64decode(text[len(a):-len(b)],validate=True)))
    assert len(data["panels"])==len(data["actors"])*len(data["seeds"]) and all(\
            len(v["rows"])==(48 if data["full"] else 4) for v in data["panels"])
    node=shutil.which("node")
    if not node:
        raise RuntimeError("Need Node for control checks")
    result=subprocess.run([node,"-",str(p)],input=JS.encode("utf-8"),timeout=900,stderr=subprocess.PIPE)
    if result.returncode:
        raise ValueError("Interaction test failed. Raw messages remain private.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    check(**vars(cli.parse_args()))
