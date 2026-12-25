"use strict";

// A rigid transform places all frames in the coordinate system of the first
// observation. The viewer changes only the viewing angle and orthographic scale.
const handView = (() => {
  const get = (name) => document.getElementById(name);
  const area = get("hand-orbit");
  const ctx = area.getContext("2d");
  const panel = get("hand-study");
  const display = get("film-dialog");
  const palette = [
    { dark:"#925510", light:"#ffd180", mid:"#d99529", trail:"#ae6a09", tip:"#fff2ca" },
    { dark:"#902612", light:"#ffac8b", mid:"#d14730", trail:"#b13b28", tip:"#ffe2d7" },
  ];
  const bones = [];
  for (const root of [1,5,9,13,17]) {
    bones.push([0,root,4.7], [root,root+1,4.2], [root+1,root+2,3.8], [root+2,root+3,3.5]);
  }
  bones.push([5,9,3.2],[9,13,3.2],[13,17,3.2]);
  let track = null, index = 0, yaw = 0, pitch = 0, drag = null;
  let samples = [], bounds = null, showPath = true;
  const spans = [get("span-left"),get("span-right")];
  const pad = (n) => (n / 10).toFixed(1) + " cm";
  function turn([x,y,z]) {
    const ct = Math.cos(yaw), st = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const z1 = z*ct - x*st;
    return [x*ct + z*st, y*cp - z1*sp, y*sp + z1*cp];
  }
  function fit() {
    const lo = [Infinity,Infinity,Infinity], hi = lo.map(n=>-n);
    for (const sample of samples) for (const hand of sample) for (const point of hand) {
      const p=turn(point);
      for(let d=0;d<3;d++) {
        lo[d]=Math.min(lo[d],p[d]); hi[d]=Math.max(hi[d],p[d]);
      }
    }
    return {cx:(lo[0]+hi[0])/2,cy:(lo[1]+hi[1])/2,scale:Math.min(800/(hi[0]-lo[0]+16),492/(hi[1]-lo[1]+16),3.85)};
  }
  function project(p) {
    const [x,y,z]=turn(p);
    return [480+(x-bounds.cx)*bounds.scale,348+(y-bounds.cy)*bounds.scale,z];
  }
  function stroke(points,paint,width,dashes=[]) {
    ctx.strokeStyle=paint;
    ctx.lineWidth=width;
    ctx.setLineDash(dashes);
    ctx.beginPath();
    for (const [x,y] of points) ctx.lineTo(x,y);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function circle([x,y],r,fill) {
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);
    ctx.fillStyle=fill;
    ctx.fill();
  }
  function joint(p,tint,j,scale) {
    const r=scale*(j===0?8:j%4===0?5.15:4.6);
    const [x,y]=p;
    const gloss=ctx.createRadialGradient(x-r*.32,y-r*.4,r*.04,x,y,r);
    gloss.addColorStop(0,tint.tip);
    gloss.addColorStop(.33,tint.light);
    gloss.addColorStop(.67,tint.mid);
    gloss.addColorStop(1,tint.dark);
    circle(p,r+.9,tint.dark);
    circle(p,r,gloss);
    if(j===4||j===8)circle(p,r*.48,"#fffefa");
  }
  function bond(a,b,tint,r) {
    const dx=b[0]-a[0],dy=b[1]-a[1],length=Math.hypot(dx,dy);
    if(length<.25)return;
    const nx=-dy/length*r,ny=dx/length*r;
    const light=(ny+nx*.55)>0 ? 1:-1;
    const grad=ctx.createLinearGradient(a[0]-nx*light,a[1]-ny*light,a[0]+nx*light,a[1]+ny*light);
    grad.addColorStop(0,tint.mid);grad.addColorStop(.2,tint.light);
    grad.addColorStop(.58,tint.mid);grad.addColorStop(1,tint.dark);
    stroke([a,b],grad,r*2);
  }
  function draw() {
    if(!track || !display.open || panel.hidden)return;
    if(!bounds)bounds=fit();
    ctx.clearRect(0,0,960,728);
    ctx.lineJoin=ctx.lineCap="round";
    // Equal world distances have the same scale throughout a replay.
    const gap=50*bounds.scale;
    for(let x=480-12*gap;x<960;x+=gap)for(let y=348-10*gap;y<728;y+=gap){
      if(x>0&&y>0)circle([x,y],1.65,"#9d836048");
    }
    const layers=[];
    const pose=samples[index].map(hand=>hand.map(project));
    for (let h=0;h<2;h++) {
      const points=pose[h];
      const ink=palette[h];
      if(showPath) {
        const route=samples.map(sample=>project(sample[h][0]));
        stroke(route,ink.trail+"41",3.3,[4,7]);
        stroke(route.slice(0,index+1),ink.trail+"cc",4.2);
        circle(route[0],7,ink.trail);circle(route[0],4,"#fffefa");
      }
      const outline=[0,1,5,9,13,17].map(n=>points[n]);
      ctx.beginPath();
      for(const p of outline)ctx.lineTo(p[0],p[1]);
      ctx.closePath();
      ctx.fillStyle=ink.mid+"20";ctx.fill();
      const size=Math.min(3.3,Math.max(1.22,bounds.scale));
      for(const [a,b,r] of bones) {
        const A=points[a],B=points[b];
        layers.push([(A[2]+B[2])*.5+2,()=>bond(A,B,ink,r*size)]);
      }
      points.forEach((p,j)=>layers.push([p[2]-4.5,()=>joint(p,ink,j,size)]));
      stroke([points[4],points[8]],ink.dark+"bf",2.5,[4,6]);
      spans[h].textContent=pad(track.span[index][h]);
    }
    layers.sort((a,b)=>b[0]-a[0]);
    for(const [,paint] of layers)paint();
    const start=34,y=627;
    stroke([[start,y-5],[start,y+5],[start,y],[start+gap,y],[start+gap,y-5],[start+gap,y+5]],"#756c62",2.4);
    ctx.fillStyle="#655c52";ctx.font="500 20px system-ui, sans-serif";ctx.fillText("5 cm",start+gap+11,y+6);
  }
  function watch(data,k) {
    if(!data?.xyz || panel.hidden || !display.open)return;
    if(track!==data) {
      track=data;
      samples=track.xyz.map(raw=>[0,1].map(h=>Array.from({length:21},(_,n)=>{
        const i=63*h+3*n;
        return [raw[i]*.1,raw[i+1]*.1,raw[i+2]*.1];
      })));
      reset();
      setReading();
    }
    index=Math.max(0,Math.min(k,samples.length-1));
    draw();
  }
  function setReading(){
    get("median-left").textContent=track.median[0].toFixed(1)+" mm";
    get("median-right").textContent=track.median[1].toFixed(1)+" mm";
    get("study-frames").textContent=track.t.length;
  }
  function reset(){yaw=0;pitch=0;bounds=null;}
  const home=get("hand-reset");
  home.onclick=()=>{reset();draw();};
  const paths=get("hand-paths");
  paths.onclick=()=>{
    showPath=!showPath;
    paths.setAttribute("aria-pressed",String(showPath));
    draw();
  };
  const rotate=(a,b)=>{
    yaw=a;pitch=Math.max(-1.5,Math.min(1.5,b));bounds=null;draw();
  };
  area.onpointerdown=(e)=>{
    if(!e.isPrimary)return;
    area.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,a:yaw,b:pitch};
  };
  area.onpointermove=(e)=>{
    if(!drag || !area.hasPointerCapture(e.pointerId))return;
    const d=3.6/Math.max(area.clientWidth,300);
    rotate(drag.a+(e.clientX-drag.x)*d,drag.b-(e.clientY-drag.y)*d);
  };
  area.onlostpointercapture=()=>{drag=null;};
  area.onkeydown=(e)=>{
    const turn={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[e.key];
    if(!turn && e.key!=="Home")return;
    e.stopPropagation();e.preventDefault();
    if(turn)rotate(yaw+turn[0],pitch+turn[1]);else home.click();
  };
  function setMode(is3D,data,k) {
    panel.hidden=!is3D;
    display.classList.toggle("side-by-side",is3D);
    get("study-switch").setAttribute("aria-pressed",String(is3D));
    get("study-switch").textContent=is3D?"Video only":"3D replay";
    if(is3D)watch(data,k);
  }
  function clear(){
    track=null;samples=[];bounds=null;
    ctx.clearRect(0,0,960,728);
    for(const span of [...spans,get("median-left"),get("median-right"),get("study-frames")]) span.textContent="—";
  }
  return {watch,setMode,clear};
})();
