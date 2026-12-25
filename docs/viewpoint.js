"use strict";
(() => {
  const data = observationWindow;
  const byID = (name) => document.getElementById(name);
  const section = byID("viewpoint");
  const left = byID("moving-view").getContext("2d");
  const right = byID("fixed-view").getContext("2d");
  const video = byID("reference-video");
  const play = byID("reference-play");
  const scrub = byID("reference-seek");
  const angleButton = byID("reference-angle");
  const rateButton = byID("reference-rate");
  const max = data.xyz.length - 1;
  const speedList = [0.25, 0.5, 1];
  const chains = [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],[0,13,14,15,16],[0,17,18,19,20],[5,9,13,17]];
  const gold = "#bd791a", red = "#bb402a";
  const bright = ["#ffdc7b", "#ff7861"];
  const progress = (t) => Math.min(max, Math.max(0, Math.round(t * data.fps)));
  const home = [0,110,388];
  let mode = false;
  let yaw = 0, pitch = 0;
  let request = null;
  let current = 0;
  let speed = 0;
  let loaded = false;
  let visible = false;
  let wanted = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const shifted = (xyz) => {
    if (!mode) return xyz;
    const [x,y,z] = xyz.map((v,i) => v-home[i]);
    const X = x*Math.cos(yaw)+z*Math.sin(yaw);
    const Z = z*Math.cos(yaw)-x*Math.sin(yaw);
    return [X+home[0],y*Math.cos(pitch)-Z*Math.sin(pitch)+home[1],
      y*Math.sin(pitch)+Z*Math.cos(pitch)+home[2]];
  };
  const project = (point) => {
    const [x,y,z] = shifted(point);
    const factor = mode ? 1.27 : 1;
    return [data.K[0][0]*x/z*factor+480, data.K[1][1]*y/z*factor+(mode ? 248 : 364),z];
  };
  function line(ctx, points, stroke, width, dashed = false) {
    ctx.beginPath();
    ctx.moveTo(points[0][0],points[0][1]);
    for (const p of points.slice(1)) ctx.lineTo(p[0],p[1]);
    ctx.strokeStyle=stroke;
    ctx.lineWidth=width;
    ctx.lineCap=ctx.lineJoin="round";
    if (dashed) ctx.setLineDash([9,10]);
    ctx.stroke();
    if (dashed) ctx.setLineDash([]);
  }
  function dot(ctx,point,radius,color,rim="transparent",weight=0) {
    ctx.beginPath();ctx.arc(point[0],point[1],radius,0,2*Math.PI);
    ctx.fillStyle=color;ctx.fill();
    if (weight>0) { ctx.strokeStyle=rim;ctx.lineWidth=weight;ctx.stroke(); }
  }
  function gesture(ctx,points,h,photo) {
    const tint = h ? red : gold;
    const color = photo ? bright[h] : tint;
    if (!photo) {
      const palm = [0,5,9,13,17,0].map(i=>points[i]);
      line(ctx,palm,color+"41",1);
      ctx.fillStyle=color+"13";
      ctx.fill();
    }
    for (const sequence of chains) {
      const bone = sequence.map(i=>points[i]);
      if (photo) line(ctx,bone,"#27150c88",6.5);
      line(ctx,bone,color,photo?3.2:4.6);
    }
    const pts=points.map((p,i)=>[p,i]).sort(([a],[b])=>(b[2]||0)-(a[2]||0));
    for (const [p,i] of pts) {
      const tip=i%4===0;
      if (photo) dot(ctx,p,tip?6.8:4,"#fff8ed",color,2);
      else {
        const r=(i===0?11:tip?9:6)*Math.min(1.3,370/p[2]);
        const gradient=ctx.createRadialGradient(p[0]-r*.3,p[1]-r*.42,0,p[0],p[1],r);
        gradient.addColorStop(0,h?"#f7b7a2":"#ffe4a5");
        gradient.addColorStop(1,tint);
        dot(ctx,p,r+1,"#fffef6");
        dot(ctx,p,r,gradient);
      }
    }
  }
  function field(ctx) {
    if (!mode) {
      for(let j=0;j<960;j+=80)line(ctx,[[j,0],[j,728]],"#e6dbcc",1);
      for(let j=44;j<728;j+=80)line(ctx,[[0,j],[960,j]],"#e6dbcc",1);
      line(ctx,[[480,0],[480,728]],"#c7b8a7",1.4,true);
      line(ctx,[[0,364],[960,364]],"#c7b8a7",1.4,true);
    } else {
      for (let x=-300;x<=300;x+=50) line(ctx,[project([x,200,208]),project([x,200,633])],"#d9cdbc",1);
      for (let z=208;z<=633;z+=50) line(ctx,[project([-300,200,z]),project([300,200,z])],"#d9cdbc",1);
    }
  }
  function draw(k) {
    current = k;
    left.clearRect(0,0,960,728);
    right.clearRect(0,0,960,728);
    field(right);
    for(const [ctx,photo] of [[left,true],[right,false]]) {
      const poses=photo?data.video[k]:data.xyz[k].map(hand=>hand.map(project));
      const ref=photo?data.video[0]:data.xyz[0].map(hand=>hand.map(project));
      for (const h of [0,1]) {
        const route = Array.from({length:k+1},(_,t)=>photo?data.video[t][h][0]:project(data.xyz[t][h][0]));
        if (!photo) {
          for (const chain of chains)
            line(ctx,chain.map(i=>ref[h][i]),h?"#aa4f3652":"#a26a2455",2.8,true);
        }
        if (route.length>1) {
          line(ctx,route,photo?"#281a1599":"#ffffffc2",8);
          line(ctx,route,photo?bright[h]:h?red:gold,4.6);
        }
        gesture(ctx,poses[h],h,photo);
        const point = route[0];
        dot(ctx,point,12,"transparent",photo?"#fffdfa":h?red:gold,3);
        if(h===0)dot(ctx,poses[0][0],19,"transparent",photo?"#ffdc7b":gold,3.2);
      }
    }
    const [p0,p1,w,h,r] = data.motion[k];
    byID("image-delta").textContent = Math.round(p0)+" px";
    byID("fixed-delta").textContent = mode ? w.toFixed(1)+" mm" : Math.round(p1)+" px";
    byID("reference-distance").textContent = w.toFixed(1)+" mm";
    byID("reference-head").textContent = h.toFixed(1)+" cm";
    byID("reference-turn").textContent = r.toFixed(1)+"°";
    byID("reference-count").textContent=String(k).padStart(2,"0")+" / "+max;
    scrub.value=k;
    scrub.setAttribute("aria-valuetext","Step "+k+" of "+max+", "+(k/data.fps).toFixed(2)+" seconds");
  }
  function transport(){
    const playing = !video.paused;
    play.setAttribute("aria-label", playing?"Pause replay":"Play the 32 steps");
    play.querySelector("use").setAttribute("href", playing?"#pause":"#play");
  }
  function update() {
    const active = visible && wanted && !document.hidden && !document.querySelector("dialog[open]");
    if (active && loaded && video.paused) video.play().catch(transport);
    if (!active && !video.paused) video.pause();
  }
  function seek(step) {
    wanted = false;
    video.pause();
    request=step;
    if (!loaded) {
      video.preload="auto";
      return;
    }
    video.currentTime=(step+0.10)/data.fps;
    draw(step);
  }
  angleButton.onclick=()=>{
    mode=!mode;
    yaw=.46; pitch=.33;
    angleButton.setAttribute("aria-pressed", String(mode));
    angleButton.querySelector("span").textContent=mode?"Reset view":"3D view";
    angleButton.title=mode?"Reset to the original projection":"Inspect the hand targets in 3D";
    angleButton.setAttribute("aria-label",angleButton.title);
    right.canvas.dataset.rotate=String(mode);
    section.querySelector(".fixed-view>span").textContent=mode?"Drag to rotate":"Observation frame";
    byID("fixed-unit").textContent=mode?"Left wrist in 3D":"Left wrist, reprojected";
    draw(current);
  };
  let drag=null;
  right.canvas.onpointerdown=(e)=>{
    if (!mode) return;
    drag=[e.clientX,e.clientY,yaw,pitch];
    right.canvas.setPointerCapture(e.pointerId);
  };
  right.canvas.onpointermove=(e)=>{
    if (!mode || !drag) return;
    yaw = Math.min(1.1,Math.max(-1.1,drag[2]+(e.clientX-drag[0])*.006));
    pitch = Math.min(.77,Math.max(-.5,drag[3]+(e.clientY-drag[1])*.006));
    draw(current);
  };
  right.canvas.onlostpointercapture=()=>{drag=null;};
  video.onloadedmetadata=()=>{
    loaded=true;
    video.playbackRate=speedList[speed];
    if (request!==null) seek(request);
    update();
  };
  video.onplay=transport;
  video.onpause=transport;
  video.onseeked=()=>{
    if(video.paused)draw(progress(video.currentTime));
    request=null;
  };
  video.onerror=()=>{byID("reference-count").textContent="Unavailable";};
  if (video.requestVideoFrameCallback) {
    const frame=(_now,info)=>{
      if (request===null || !video.paused) draw(progress(info.mediaTime));
      video.requestVideoFrameCallback(frame);
    };
    video.requestVideoFrameCallback(frame);
  } else {
    video.ontimeupdate=()=>draw(progress(video.currentTime));
  }
  play.onclick=()=>{
    wanted=video.paused;
    request=null;
    if(wanted && current===max) video.currentTime=0;
    if(!loaded)video.preload="auto";
    update();
  };
  scrub.oninput=()=>seek(Number(scrub.value));
  rateButton.onclick=()=>{
    speed=(speed+1)%speedList.length;
    video.playbackRate=speedList[speed];
    rateButton.textContent=speedList[speed]+"×";
  };
  byID("reference-peak").onclick=()=>{
    if(mode) angleButton.click();
    seek(data.peak);
  };
  video.muted=true;video.loop=true;
  new IntersectionObserver(([entry],observer)=>{
    if(!entry.isIntersecting) return;
    video.preload="auto";
    observer.disconnect();
  },{rootMargin:"360px"}).observe(section);
  new IntersectionObserver(([entry])=>{
    visible=entry.isIntersecting;
    update();
  },{threshold:.14}).observe(video);
  new MutationObserver(update).observe(document.body,{subtree:true,attributes:true,attributeFilter:["open"]});
  document.addEventListener("visibilitychange",update);
  draw(0);transport();
})();
