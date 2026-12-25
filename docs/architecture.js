"use strict";
(() => {
  const steps = [
  [
    "Observation",
    "One image, two instructions",
    "The image and hand state stay fixed. Only the requested pen changes between the two prompts."
  ],
  [
    "Backbone",
    "Combine vision, language and state",
    "The vision encoder turns the image into features. Qwen3.5 combines them with the prompt and the current hand state."
  ],
  [
    "Training",
    "Learn from discrete actions",
    "Four frozen RVQ tokenizers encode wrist and finger motion for both hands. Their tokens supervise the backbone during training only."
  ],
  [
    "Action expert",
    "Generate continuous motion",
    "The action expert uses backbone features and the current hand state to refine noisy actions through flow matching. It never reads the action tokens."
  ],
  [
    "Prediction",
    "Follow the requested target",
    "The same noise seed produces different reaches for the black and blue pens. Each prediction covers 32 steps of hand and head motion, with 67 values per step."
  ]
];
  const fig = document.querySelector("#architecture");
  const tabs = [...fig.querySelectorAll("[data-stage]")];
  const play = fig.querySelector("#arch-play");
  const reduced=matchMedia("(prefers-reduced-motion: reduce)");
  let stage=4, elapsed=0, raf=0, last=0, visible=false, playing=false, finished=true;
  const duration=4600;
  function paint(index){
    stage=index;
    elapsed=0;
    tabs.forEach((b,i)=>{
      b.setAttribute("aria-pressed",String(i===index));
      b.style.setProperty("--pct",i<index || finished?"100%":"0%");
    });
    fig.querySelectorAll("[data-part]").forEach(p=>p.style.opacity=+p.dataset.part>index?".86":"0");
    fig.querySelectorAll("[data-flow]").forEach(p=>p.style.opacity=+p.dataset.flow>index?"0":+p.dataset.flow===index?"1":".62");
    fig.querySelector("#arch-title").textContent=steps[index][1];
    fig.querySelector("#arch-copy").textContent=steps[index][2];
  }
  function frame(now){
    if(last)elapsed+=Math.min(120,now-last);
    last=now;
    tabs[stage].style.setProperty("--pct",100*Math.min(1,elapsed/duration)+"%");
    if(elapsed>=duration){
      if(stage===4){finished=true;playing=false;sync();return;}
      paint(stage+1);
    }
    raf=requestAnimationFrame(frame);
  }
  function sync(){
    cancelAnimationFrame(raf);last=0;
    const run=playing && visible && !document.hidden && !document.querySelector("dialog[open]");
    fig.classList.toggle("flowing",run);
    play.querySelector("use").setAttribute("href",playing?"#pause":"#play");
    play.setAttribute("aria-label",(playing?"Pause":finished?"Replay":"Play")+" architecture animation");
    if(run)raf=requestAnimationFrame(frame);
  }
  play.onclick=()=>{
    if(finished){finished=false;paint(0);}
    playing=!playing;sync();
  };
  tabs.forEach((b,i)=>b.onclick=()=>{
    finished=false;playing=false;paint(i);sync();
  });
  fig.querySelector("#arch-full").onclick=()=>{
    playing=false;finished=true;paint(4);sync();
    fig.querySelector(".diagram").click();
  };
  if(!reduced.matches){playing=true;finished=false;stage=0;}
  paint(stage);sync();
  new IntersectionObserver(([e])=>{visible=e.isIntersecting && e.intersectionRatio>.25;sync();},{threshold:[0,.26]}).observe(fig.querySelector(".arch-view"));
  document.addEventListener("visibilitychange",sync);
  new MutationObserver(sync).observe(document.body,{attributes:true,subtree:true,attributeFilter:["open"]});
  reduced.onchange=()=>{if(reduced.matches){playing=false;finished=true;paint(4);sync();}};
})();
