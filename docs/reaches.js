"use strict";
(() => {
  const cases = pairedObservations;
  const root = document.getElementById("paired-test");
  const id = name => document.getElementById(name);
  const all = (s,n=root) => [...n.querySelectorAll(s)];
  const frames = all(".pair-frame");
  const names = {clear_positive:"Pass", wrong_tendency:"Miss", insufficient_evidence:"Inconclusive"};
  const trace = id("pair-time");
  const replay = id("replay-pair");
  const pose = id("pair-pose");
  const hints = ["A","B"];
  const plot = {left:"#ffcf60",right:"#ff5336"};
  const segments = [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],[0,13,14,15,16],[0,17,18,19,20],[5,9,13,17]];
  let i = 0;
  let mainHand = "right";
  let seed = 2;
  let pair;
  let step=32;
  let playTimer = 0;
  let lastTime = 0;
  let speed=0.25;
  let active=false;
  let seen=false;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const attr = (btn,v) => btn.setAttribute("aria-pressed",String(v));
  const html = (tag,className,txt) => {
    const el=document.createElement(tag);
    if (className) el.className=className;
    if (txt) el.textContent=txt;
    return el;
  };
  cases.forEach((item,j) => {
    const btn=html("button","reach-tab");
    const img=html("img");
    img.alt="";
    img.loading="lazy";
    img.width=232;
    img.height=130;
    img.src="assets/reaches/"+item.asset+".jpg";
    btn.append(img,html("span","",item.label));
    btn.onclick=()=>select(j,mainHand);
    id("pair-scenes").append(btn);
  });
  for (let j=0;j<4;j++) {
    const btn=html("button");
    btn.append(html("span","seed-mark"),document.createTextNode(String(j+1)));
    btn.onclick=()=>{seed=j; updateScores(); show(0); begin(true);};
    root.querySelector(".seed-choice").append(btn);
  }
  const path=(points,color,width,opacity) => '<polyline fill="none" stroke="'+color+'" stroke-width="'+width+'" opacity="'+opacity+'" stroke-linejoin="round" stroke-linecap="round" points="'+points.join(" ")+'"/>';
  function dot(p,r,color,border="white",width=2) {
    return '<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" stroke="'+border+'" stroke-width="'+width+'" fill="'+color+'"/>';
  }
  // Filter only display coordinates. The archived trajectories and scoring stay intact.
  const cache = new WeakMap();
  let position = 32;
  function displayFrames(c) {
    if (!cache.has(c)) cache.set(c, []);
    const bank=cache.get(c);
    if(bank[seed]) return bank[seed];
    const raw=c.pose[seed].map((p,k)=>[...p,c.traces[seed][k]]);
    const weights=[1,6,15,20,15,6,1];
    const filtered=raw.map((row,k)=>k===0||k===32?row:row.map((point,j)=>
      point.map((_,d)=>weights.reduce((sum,w,n)=>{
        const r=k+n-3;
        // Reflect around the fixed endpoints to preserve the initial and final velocities.
        const coord=r<0?2*raw[0][j][d]-raw[-r][j][d]:
          r>32?2*raw[32][j][d]-raw[64-r][j][d]:raw[r][j][d];
        return sum+w*coord;
      },0)/64)));
    return bank[seed]=filtered;
  }
  function interpolated(rows,t) {
    const k=Math.floor(t), u=t-k;
    if(!u)return rows[k];
    const a=rows[Math.max(0,k-1)], b=rows[k], c=rows[k+1], d=rows[Math.min(32,k+2)];
    return b.map((p,j)=>p.map((x,h)=>{
      const y=c[j][h],m=(y-a[j][h])/2,n=(d[j][h]-x)/2;
      const value=x+u*(m+u*(3*(y-x)-2*m-n+u*(2*(x-y)+m+n)));
      return Math.max(Math.min(x,y),Math.min(Math.max(x,y),value));
    }));
  }
  function figureData(c,animate) {
    const [x,y,x2,y2]=c.box;
    const color=plot[c.hand];
    const corners = [[x-5,y-5,1,1],[x2+5,y-5,-1,1],[x-5,y2+5,1,-1],[x2+5,y2+5,-1,-1]];
    const lines=corners.map(([a,b,dx,dy])=>"M"+a+","+(b+dy*12)+"v"+(-dy*12)+"h"+(dx*12)).join(" ");
    let svg='<g stroke-linecap="round" stroke-linejoin="round"><path stroke="#271b10" opacity=".47" stroke-width="7" d="'+lines+'"/><path stroke="white" stroke-width="3.7" fill="none" d="'+lines+'"/>';
    const useSmooth=animate;
    const rows=useSmooth?displayFrames(c):null;
    const sample=useSmooth?interpolated(rows,position):null;
    const p=sample?sample.slice(0,21):c.pose[seed][step];
    const points=sample?rows.slice(0,Math.floor(position)+1).map(row=>row[21]):c.traces[seed].slice(0,step+1);
    if(sample && position%1)points.push(sample[21]);
    if (pose.checked) {
      for (const chain of segments) {
        const data=chain.map(j=>p[j]);
        svg+=path(data,"#251816",5.4,.42)+path(data,"#fffdfa",2.65,.97);
      }
      svg+=p.map((pt,j)=>dot(pt,j%4===0?4.2:3.2,color,"#261a13",1.5)).join("");
    }
    svg+=path(points,"#231a14",9,.72)+path(points,color,5.4,1);
    svg+=dot(points[0],6.5,"#fff","#2b1f16",2.6)+dot(points.at(-1),8,color,"#281e15",2.6);
    return svg+"</g>";
  }
  function show(value,animate=true) {
    position=Math.min(32,Math.max(0,value));
    step=Math.floor(position);
    trace.value=step;
    trace.setAttribute("aria-valuetext","Step "+step+" of 32");
    id("pair-position").textContent=String(step).padStart(2,"0")+" / 32";
    pair.pair.forEach((c,j)=>{
      const layer=frames[j].querySelector("svg");
      layer.innerHTML=figureData(c,animate);
      layer.setAttribute("aria-label",c.hand+" hand reaching for "+c.target.toLowerCase()+", step "+step+", seed "+(seed+1));
    });
  }
  function playState(playing) {
    replay.setAttribute("aria-label",playing?"Pause both predictions":"Replay both predictions");
    replay.querySelector("use").setAttribute("href",playing?"#pause":"#play");
  }
  function pause() {
    if(playTimer)cancelAnimationFrame(playTimer);

    playTimer=0;
    playState(false);
  }
  function begin(automatic=false) {
    pause();
    if (automatic && (reduced.matches||!active)) {show(32);return;}
    if (step===32) show(0);
    lastTime=performance.now()-position*1000/(30*speed);
    playState(true);
    const animate=now=>{
      if(document.hidden || !active || document.querySelector("dialog[open]")) return pause();
      const value=Math.max(0,(now-lastTime)*30*speed/1000);
      const k=value;
      if(position!==k)show(k,true);
      if(step>=32) return pause();
      playTimer=requestAnimationFrame(animate);
    };
    playTimer=requestAnimationFrame(animate);
  }
  function instruction(c,j) {
    const sentence=frames[j].querySelector(".pair-sentence>div");
    const highlight=html("b","highlighted",pair.factor==="target"?c.target.toLowerCase():c.hand+" hand");
    sentence.replaceChildren("Lift the ");
    if(pair.factor==="target") sentence.append(highlight," with the "+c.hand+" hand.");
    else sentence.append(c.target.toLowerCase()+" with the ",highlight,".");
  }
  function updateScores() {
    const testingHand=pair.factor==="hand";
    const yes=pair.scores[seed]==="clear_positive";
    const total=pair.scores.filter(s=>s==="clear_positive").length;
    const metric=testingHand?"Hand choice":"Reach direction";
    const message=metric+" · A "+names[pair.pair[0].status[seed]].toLowerCase()+" / B "+names[pair.pair[1].status[seed]].toLowerCase();
    id("pair-status").textContent=message;
    id("pair-status").dataset.passed=String(yes);
    id("pair-tally").textContent="Paired passes · "+total+" of 4 seeds";
    all(".seed-choice button").forEach((b,n)=>{
      attr(b,n===seed);
      b.dataset.verdict=pair.scores[n];
      b.setAttribute("aria-label","Seed "+(n+1)+", "+names[pair.scores[n]]);
      b.title=names[pair.scores[n]];
    });
    const captions=root.querySelector(".reach-instructions");
    captions.replaceChildren();
    for (const [j,c] of pair.pair.entries()){
      const text=html("div");
      text.append(html("strong","",hints[j]),html("span","",c.command));
      captions.append(text);
    }
    id("pair-criterion").textContent=testingHand?
      "Hand selection requires at least 1 cm of mean motion for the requested hand and a lead of at least 0.5 cm over the other hand. We average across all 21 points and 32 future steps.":
      "Target selection requires at least 1 cm of fingertip-centroid displacement and 5 pixels in the source image. The reach must fall within 45° of the target direction and favor it by at least 20% of the angle between the two targets.";
    const headings=testingHand?["Prompt","Hand motion","Lead","Result"]:["Prompt","3D shift","2D shift","Direction error","Lead / minimum","Result"];
    const head=html("thead"),row=html("tr");
    for(const t of headings)row.append(html("th","",t));
    head.append(row);
    const body=html("tbody");
    for (const [j,c] of pair.pair.entries()){
      const v=c.values[seed];
      const cols=testingHand?[v[0].toFixed(2)+" cm",v[1].toFixed(2)+" cm"]:
        [v[0].toFixed(2)+" cm",v[1].toFixed(1)+" px",v[2].toFixed(1)+"°",v[3].toFixed(1)+"° / "+v[4].toFixed(1)+"°"];
      const rw=html("tr");
      rw.append(html("th","",hints[j]));
      for(const s of cols)rw.append(html("td","",s));
      rw.append(html("td","",names[c.status[seed]]));
      body.append(rw);
    }
    id("pair-metrics").replaceChildren(head,body);
  }
  function select(index,hand,autoreplay=true) {
    pause();
    i=index;
    mainHand=hand;
    const item=cases[i];
    pair=item.pairs.find(r=>r.pair[0].hand===hand)||item.pairs[0];
    all(".reach-tab").forEach((b,j)=>attr(b,i===j));
    root.querySelector(".pair-hands").hidden=item.pairs.length===1;
    all(".pair-hands button").forEach(b=>attr(b,b.dataset.hand===hand));
    id("pair-comparison").textContent=pair.factor==="target"?"Same hand, different targets":"Same target, different hands";
    const [x,y,w,h]=pair.viewport;
    frames.forEach((panel,j)=>{
      const c=pair.pair[j];
      const img=panel.querySelector("img");
      const url="assets/reaches/"+item.asset+".jpg";
      if(img.getAttribute("src")!==url)img.src=url;
      img.style.width=(960/w*100)+"%";
      img.style.height=(540/h*100)+"%";
      img.style.left=(-x/w*100)+"%";
      img.style.top=(-y/h*100)+"%";
      const svg=panel.querySelector("svg");
      svg.setAttribute("viewBox",pair.viewport.join(" "));
      svg.setAttribute("preserveAspectRatio","none");
      instruction(c,j);
    });
    updateScores();
    show(32);
    if(autoreplay)begin(true);
  }
  replay.onclick=()=>playTimer?pause():begin();
  trace.oninput=()=>{pause();show(+trace.value,false);};
  pose.onchange=()=>show(position,!trace.matches(":focus"));
  id("pair-speed").onclick=()=>{
    speed=speed===1?.25:speed*2;
    id("pair-speed").textContent=speed+"×";
    if(playTimer)begin();
  };
  for(const button of all(".pair-hands button"))button.onclick=()=>select(i,button.dataset.hand);
  for(const link of document.querySelectorAll("[data-pair-hand]")){
    link.onclick=()=>{
      seed=link.dataset.pairHand==="left"?1:2;
      select(0,link.dataset.pairHand);
      root.scrollIntoView({block:"start"});
    };
  }
  document.addEventListener("paidex:hand-example",()=>{
    seed=1;
    select(cases.findIndex(item=>item.asset==="black"),"left",false);
    seen=false;
    if(active)begin(true);
  });
  select(0,"right",false);
  new IntersectionObserver(([entry])=>{
    active=entry.isIntersecting&&entry.intersectionRatio>=.28;
    if(!active)pause();
    else if (!seen) {seen=true;begin(true);}
  },{threshold:[0,.28]}).observe(id("pair-frames"));
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
})();
