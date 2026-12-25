const actionFraming = {"cap": [[0, 318, 183, 325], [12, 337, 199, 281], [30, 338, 201, 279], [36, 335, 164, 303], [44, 173, 180, 303], [49, 169, 207, 264], [62, 169, 208, 264], [65, 171, 193, 280], [71, 225, 143, 318], [81, 246, 133, 303], [95, 249, 130, 260], [108, 250, 137, 260], [113, 280, 152, 290], [120, 329, 205, 287], [130, 329, 205, 287]], "cap-alt": [[0, 339, 197, 309], [14, 342, 208, 259], [28, 342, 208, 259], [33, 332, 159, 303], [39, 218, 152, 370], [46, 171, 205, 290], [62, 176, 206, 287], [67, 195, 164, 310], [74, 245, 155, 343], [95, 255, 141, 267], [105, 257, 143, 267], [109, 279, 146, 290], [116, 316, 203, 293], [127, 318, 203, 293]], "hang": [[0, 240, 168, 332], [10, 257, 172, 307], [21, 270, 181, 280], [25, 270, 176, 282], [29, 253, 144, 287], [34, 249, 104, 277], [45, 249, 105, 270], [49, 250, 119, 267], [52, 252, 124, 301]], "place": [[0, 195, 151, 293], [3, 205, 132, 352], [6, 213, 152, 308], [11, 219, 161, 346], [17, 226, 154, 344], [20, 236, 139, 321], [23, 241, 168, 303], [31, 243, 166, 309]], "place-alt": [[0, 200, 145, 286], [6, 223, 150, 341], [14, 226, 158, 355], [17.5, 242, 135, 344], [20, 246, 165, 328], [28.4, 240, 164, 321]], "pack": [[0, 236, 176, 356], [12, 212, 182, 348], [29, 209, 186, 348], [34, 209, 186, 340], [38, 214, 158, 362], [43, 244, 103, 352], [48, 262, 101, 344], [55, 277, 99, 343], [63, 302, 103, 349], [77, 295, 111, 339], [83, 294, 133, 358], [91, 295, 145, 311], [103, 296, 136, 274], [111.8, 300, 141, 321]], "uncap": [[0, 343, 173, 315], [14, 370, 187, 284], [33, 367, 189, 285], [38, 339, 103, 328], [44, 311, 113, 338], [51, 298, 81, 277], [64, 298, 80, 277], [68, 245, 101, 362], [72, 139, 169, 302], [77, 130, 201, 269], [80, 132, 202, 269], [88, 303, 146, 399], [95, 348, 135, 316], [104, 341, 195, 294], [115, 333, 195, 313], [118.7, 278, 180, 335]], "plug": [[0, 171, 177, 342], [10, 139, 188, 278], [27, 145, 197, 310], [31, 176, 184, 321], [37, 237, 168, 356], [44, 275, 163, 325], [48, 279, 188, 296], [52, 281, 199, 283], [56, 281, 181, 320]], "hang-alt": [[0, 244, 174, 350], [8, 254, 184, 310], [16, 254, 192, 302], [19, 258, 156, 316], [23, 252, 97, 317], [31, 250, 101, 289], [36, 261, 128, 318]], "lift": [[0, 183, 189, 330], [10, 144, 199, 309], [16, 139, 202, 297], [23, 178, 135, 374], [27, 222, 116, 361], [34, 240, 125, 350], [41, 258, 138, 380], [50, 264, 119, 380], [55, 261, 101, 349], [60, 251, 107, 367], [66, 249, 107, 369], [70, 246, 108, 376], [75.9, 250, 139, 424]]};
// Optional editorial crops, measured on a 512 by 288 preview of each restored recording.
// The browser reuses the same video element and clock when the view changes.
(() => {
  let requested = false;
  const landmark = (keys, sec) => {
    const first = Math.max(0, keys.findLastIndex(row => row[0] <= sec));
    const a = keys[first], b = keys[Math.min(first + 1,keys.length - 1)];
    const t = Math.min(1, Math.max(0,(sec - a[0]) / Math.max(0.001,b[0] - a[0])));
    const weight = t * t * (3 - 2 * t);
    const [x,y,width] = a.slice(1).map((v,n) => v + weight * (b[n+1] - v));
    const scale = 512 / width;
    const position = (center,span) => 100 * Math.min(0,Math.max(1-scale, .5-scale*center/span));
    return "translate("+position(x,512)+"%,"+position(y,288)+"%) scale("+scale+")";
  };
  window.trialFraming = (key, seconds) => landmark(actionFraming[key], seconds);
  const timeCode = t => [Math.floor(t/60),Math.floor(t%60)].map(n=>String(n).padStart(2,"0")).join(":");
  window.attachShotView = (f,v) => {
    const keys = actionFraming[f.key === "seal" ? "pack" : f.key];
    if (!keys) return;
    const viewer = document.getElementById("viewer");
    const panel = document.createElement("div");
    const frame = document.createElement("div");
    panel.className="trial-screen";
    frame.className="tracked-frame";
    panel.append(frame);
    const controls = document.createElement("div");
    controls.className = "close-transport";
    controls.innerHTML = '<button type="button"><svg aria-hidden="true"><use href="#play"/></svg></button><output aria-live="off">00:00</output><input type="range" aria-label="Seek through the full recording" min="0" value="0" step="0.01"><span>'+timeCode(f.recording.duration)+'</span>';
    const switcher = document.createElement("button");
    switcher.type = "button";
    switcher.className = "shot-choice";
    switcher.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5"/><circle cx="12" cy="12" r="4"/></svg><span>Close-up</span>';
    const scrub=controls.querySelector("input"), clock=controls.querySelector("output"), button=controls.querySelector("button");
    scrub.max = f.recording.duration;
    v.replaceWith(panel);
    frame.append(v);
    panel.append(controls);
    viewer.querySelector(".viewer-top").insertBefore(switcher,viewer.querySelector("#close-view"));
    let pending=null;
    let hidden=false;
    const update=()=>{
      if (hidden || !requested) return;
      v.style.transform=landmark(keys,v.currentTime);
      scrub.value=v.currentTime;
      clock.textContent=timeCode(v.currentTime);
      scrub.setAttribute("aria-valuetext",timeCode(v.currentTime)+" of "+timeCode(f.recording.duration));
    };
    const run=()=>{
      pending=null;
      if (hidden || !requested) return;
      update();
      if(!v.paused && !v.ended) pending=requestAnimationFrame(run);
    };
    const state=()=>{
      button.setAttribute("aria-label",v.paused?"Play recording":"Pause recording");
      button.querySelector("use").setAttribute("href",v.paused?"#play":"#pause");
      if(!v.paused && requested && !pending)run();
    };
    const apply=()=>{
      panel.classList.toggle("magnified",requested);
      switcher.setAttribute("aria-pressed",String(requested));
      switcher.title=requested?"Restore the full view":"Follow the object in a tighter crop";
      switcher.querySelector("span").textContent=requested?"Full view":"Close-up";
      v.controls=!requested;
      controls.hidden=!requested;
      if(!requested)v.style.removeProperty("transform");
      state();
      update();
    };
    const toggle=()=>{if (v.paused)v.play().catch(state);else v.pause();};
    button.onclick=toggle;
    v.addEventListener("click",()=>{if(requested)toggle();});
    scrub.oninput=()=>{v.currentTime=Number(scrub.value);update();};
    switcher.onclick=()=>{requested=!requested;apply();};
    for (const name of ["seeked","loadedmetadata","timeupdate"])v.addEventListener(name,update);
    for (const name of ["play","pause","ended"])v.addEventListener(name,state);
    const end=()=>{
      hidden=true;
      if(pending) cancelAnimationFrame(pending);
      switcher.remove();
    };
    v.addEventListener("emptied",()=>{ if (!v.hasAttribute("src")) end(); });
    v.releaseShot = end;
    apply();
  };
})();
