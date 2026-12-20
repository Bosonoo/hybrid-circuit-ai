"""Exercise the private ALMANAC display in Node without any window or network."""
from pathlib import Path
import argparse
import json
import re
import shutil
import subprocess

TEST=r"""
const vm=require('vm'),body=require('fs').readFileSync(process.argv[2],"utf8");
function ok(x){if(!x)throw Error('viewer mismatch')}
const records=body.match(/id="records">([\s\S]*?)<\/script>/)[1],src=body.match(/<script>([\s\S]+?)<\/script>/)[1];
let points=0,handler=null;
class Tag {
 constructor(){this.children=[];this.textContent="";this.value="0"}
 replaceChildren(){this.children=[]}
 append(node){this.children.push(node)}
 getContext(){return {beginPath(){},stroke(){},strokeRect(){},fillRect(){},fillText(){},fill(){},lineTo(){},moveTo(){},arc(x,y){ok(x>=0&&x<800&&y>=0&&y<340);points++;}}}
}
let tags={}; for(const match of body.matchAll(/ id="([^"]+)"/g))tags[match[1]]=new Tag();
tags.records.textContent=records;tags.panel.value="familiar";tags.arm.value="across";
const api={document:{getElementById:id=>tags[id],createElement:()=>new Tag()},
 setInterval:f=>{handler=f;return 7},clearInterval:()=>{handler=null}};
const run=vm.createContext(api);
vm.runInContext(src,run);
const data=JSON.parse(records);
let pairs=0,pads=0,ticks=0;
for(const a of ["local","across"]){
 tags.arm.value=a;tags.arm.onchange();
 for(const v in data.panels){
  tags.panel.value=v;tags.panel.onchange();
  for(let i=0;i<24;i++){
   ok(tags.sample.textContent===(i+1)+" of 24");
   for(const k of [0,1]){
    const row=data.panels[v][i*2+k];
    ok(tags["sentence"+k].textContent===row.text);
    ok(tags["list"+k].children.length===6);
    ok(tags["view"+k].hidden===(v!=="familiar"));
   }
   if(v==="familiar"){
    for(let mode=0;mode<2;mode++){
     tags.kind.value=String(mode);tags.kind.onchange();
     tags.seek.value=0;tags.seek.oninput();tags.play.onclick();let n=0;
     while(handler&&n<=721){handler();n++}
     ok(n===Number(tags.seek.max)&&n===Number(tags.seek.value));
     pads+=2;
     for(const k of [0,1])ticks+=data.tapes[a][(2*i+k)*2+mode].trace.length-1;
    }
   }
   pairs++;tags.next.onclick();
  }
  if(!tags.miss.disabled){
   tags.miss.onclick();
   ok(tags.score0.className==="fail"||tags.score1.className==="fail");
   for(let guard=0;guard<24&&tags.sample.textContent!=="1 of 24";guard++)tags.prev.onclick();
  }
 }
}
ok(pads===192&&pairs===336&&points>ticks);
console.log('Verified',pairs,'comparisons',pads,'pad runs',ticks,'ticks');
"""


def check(root,name):
    assert re.fullmatch("[a-z0-9_]+",name)
    file=root/"private_readings"/(name+".html")
    src=file.read_text(encoding="utf8")
    before,after=Path(__file__).with_name("almanac_view.html").read_text(encoding="utf8").split("__PAYLOAD__")
    assert src.startswith(before) and src.endswith(after)
    data=src[len(before):-len(after)]
    assert "<" not in data and ">" not in data and json.loads(data)["seed"] in (1,2,3)
    subprocess.run([shutil.which("node"),"-",str(file)],input=TEST.encode(),check=True,timeout=60)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    check(**vars(cli.parse_args()))
