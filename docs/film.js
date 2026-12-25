"use strict";

(() => {
  const chapters = [
  [
    "intro",
    0.0,
    "Paidex"
  ],
  [
    "pen",
    8.358633,
    "Two hands, one marker"
  ],
  [
    "scale",
    20.155922,
    "200,000 hours of human demonstrations"
  ],
  [
    "spray-bottle-1",
    24.655922,
    "Seat the funnel"
  ],
  [
    "spray-bottle-2",
    29.155922,
    "Pour into the funnel"
  ],
  [
    "windows",
    36.355922,
    "Which motion windows survive?"
  ],
  [
    "paired",
    43.155922,
    "Switch the requested hand"
  ],
  [
    "tube",
    50.089256,
    "Test tube uncapping"
  ],
  [
    "pack",
    58.330635,
    "Milk tea packing"
  ],
  [
    "liner",
    67.430635,
    "Trash bag lifting"
  ],
  [
    "plug",
    75.897302,
    "Connector insertion"
  ],
  [
    "results",
    87.197302,
    "Results across six physical tasks"
  ]
];
  const report = document.getElementById("report-film");
  const panel = document.getElementById("project-film");
  const select = document.getElementById("movie-story");
  const visit = document.getElementById("movie-visit");
  const open = document.getElementById("open-overview");
  const recording = {
    intro: ["hang",42.02], tube: ["uncap",59.74], pack: ["pack",49.14],
    liner: ["lift",50.7], plug: ["plug",44.54]
  };
  const label = {
    pen: "Compare trials", scale: "Browse captions", windows: "Inspect windows",
    paired: "Replay predictions", results: "See results",
    "spray-bottle-1": "Read caption", "spray-bottle-2": "Read caption"
  };
  let nextAction = null, last = -1;
  chapters.forEach(([,at,name],i) => {
    select.add(new Option(time(Math.round(at))+"    "+name,String(i)));
  });
  function update(index) {
    if (last === index) return;
    last = index;
    select.value=String(index);
    visit.textContent=(label[chapters[index][0]] || "Full recording") + " ↗";
  }
  function readTime() {
    if (report.seeking || !panel.open) return;
    const i=chapters.findLastIndex(([,t])=>t<=report.currentTime+.001);
    update(Math.max(0,i));
  }
  function launch() {
    if(panel.open)return;
    movie.pause();
    dropPreview();
    panel.showModal();
    report.muted=true;
    report.src=document.getElementById("save-film").getAttribute("href");
    report.currentTime=0;
    update(0);
    tryPlay(report);
  }
  select.onchange=()=>{
    const index=+select.value;
    report.currentTime=chapters[index][1]+.008;
    update(index);
    tryPlay(report);
  };
  report.ontimeupdate=readTime;
  report.onseeked=readTime;
  open.onclick=launch;
  document.getElementById("exit-film").onclick=()=>panel.close();
  panel.onclick=e=>{if(e.target===panel)panel.close();};
  panel.addEventListener("close",()=>{
    report.pause();
    report.removeAttribute("src");
    report.load();
    if (nextAction) {
      const fn=nextAction;
      nextAction=null;
      fn();
    } else playIfVisible();
  });
  function scroll(id) {
    document.getElementById(id).scrollIntoView({block:"start"});
  }
  visit.onclick=()=>{
    const [key,t]=chapters[+select.value];
    const elapsed=Math.max(0,report.currentTime-t);
    nextAction=()=>{
      if (recording[key]) {
        const [id,from]=recording[key];
        showFilm(footage.findIndex(f=>f.key===id),true,from+elapsed);
      } else if (key==="pen") {
        document.getElementById("compare-trials").dataset.startTask="cap";
        document.getElementById("compare-trials").click();
        document.getElementById("compare-trials").dataset.startTask=category==="bimanual"?"cap":"hang";
      } else if (key==="scale") {
        document.querySelector(".library-open").click();
      } else if (key.startsWith("spray-bottle")) {
        const part=key.endsWith("1")?"0":"1";
        document.querySelector('.jump-annotation[data-go="spray-bottle"][data-at="'+part+'"]').click();
      } else if (key==="windows") {
        document.querySelectorAll("#gate-list button")[2].click();
        scroll("data");
      } else if (key==="paired") {
        document.dispatchEvent(new Event("paidex:hand-example"));
        scroll("paired-test");
      } else scroll("results");
    };
    panel.close();
  };
  document.addEventListener("visibilitychange",()=>{if(document.hidden && panel.open)report.pause();});
  if (new URLSearchParams(location.search).get("film")==="1") {
    window.addEventListener("load", launch, {once:true});
  }
})();
