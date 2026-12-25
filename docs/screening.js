"use strict";
(() => {
  const { stages, rows, ledger } = windowExamples;
  const $ = (id) => document.getElementById(id);
  const file = (name) => "assets/screening/" + name;
  const glyph = (n) => '<svg aria-hidden="true"><use href="#' + n + '"/></svg>';
  const motionOff = matchMedia("(prefers-reduced-motion: reduce)");
  const ticks = (n) => String(n).padStart(2, "0");
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const color = { red: "#de4228", orange: "#ffe08b", green: "#226e57", yellow: "#b6781b" };
  const handColors = ["#ffd261", "#ff6044"];
  const edges = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
  ];
  const SVG = "http://www.w3.org/2000/svg";
  const svg = (tag, attrs, root) => {
    let n = document.createElementNS(SVG, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    root.append(n);
    return n;
  };
  function pose(root) {
    const hands = handColors.map((base, h) => {
      const group = svg("g", {}, root);
      const edge = svg("path", { "stroke-width": 8, stroke: "#1b171497" }, group);
      const bone = svg("path", { "stroke-width": 4.2, stroke: base }, group);
      const points = svg("path", { stroke: base, "stroke-width": 8.5 }, group);
      const centers = svg("path", { stroke: "#fffcf5", "stroke-width": 4.5 }, group);
      return { group, edge, bone, points, centers, base };
    });
    const ring = svg(
      "circle",
      { r: 36, stroke: "#fff", "stroke-width": 3.5, fill: "none", visibility: "hidden" },
      root,
    );
    return (tracks, bad, highlight) => {
      if (!tracks) return;
      for (let h = 0; h < 2; h++) {
        const line = edges
          .map((row) => "M" + row.map((k) => tracks[h][k].join(",")).join("L"))
          .join("");
        const dots = tracks[h].map((p) => "M" + p.join(",") + "l.01,0").join("");
        const { group, edge, bone, points, centers } = hands[h];
        group.setAttribute("opacity", bad ? 0.6 : 1);
        bone.setAttribute("stroke-dasharray", bad ? "6 8" : "none");
        [bone, edge].forEach((el) => el.setAttribute("d", line));
        [points, centers].forEach((el) => el.setAttribute("d", dots));
      }
      ring.setAttribute("visibility", highlight ? "visible" : "hidden");
      if (highlight) {
        const [x, y] = tracks[highlight[0]][highlight[1]];
        ring.setAttribute("cx", x);
        ring.setAttribute("cy", y);
      }
    };
  }
  // Draw from the actual media time, including during seeking and slow playback.
  function controller(video, button, slider, speed, tracks, layer, render) {
    let fps = 30,
      start = 0,
      len = 33,
      rate = 0.5,
      show = true,
      running = false,
      ready = false,
      last = -1,
      wish = 0,
      raf,
      boundary = false;
    const showPose = pose(layer);
    const sync = () => {
      button.innerHTML = glyph(video.paused ? "play" : "pause");
      button.setAttribute("aria-label", video.paused ? "Play clip" : "Pause clip");
    };
    function paint(n) {
      n = clamp(Math.round(n), 0, len - 1);
      if (n === last) return;
      last = n;
      slider.value = n;
      slider.setAttribute("aria-valuetext", "Frame " + n + " of " + (len - 1));
      slider.style.setProperty("--position", (100 * n) / Math.max(1, len - 1) + "%");
      const state = render(n);
      const active = show && !!state?.points;
      layer.toggleAttribute("hidden", !active);
      layer.style.display = active ? "block" : "none";
      if (active) showPose(state.points, state.bad, state.highlight);
    }
    function go(n, stop = false) {
      if (stop) api.pause();
      n = clamp(Math.round(n), 0, len - 1);
      wish = n;
      if (ready) video.currentTime = (start + n + 0.02) / fps;
      paint(n);
    }
    function play() {
      if (!ready || !running || document.hidden || len < 2) return;
      if (video.paused)
        video.play().catch(() => {
          sync();
        });
    }
    function step() {
      if (!ready || video.paused) return;
      if (!video.seeking) {
        const n = Math.floor(video.currentTime * fps + 0.0004) - start;
        if (n >= len) {
          go(0);
        } else if (n >= 0) paint(n);
      }
      raf = requestAnimationFrame(step);
    }
    video.onloadedmetadata = () => {
      ready = true;
      video.playbackRate = rate;
      go(wish);
      play();
    };
    video.onplaying = () => {
      sync();
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(step);
    };
    video.onpause = () => {
      sync();
      cancelAnimationFrame(raf);
    };
    video.onended = () => {
      go(0);
      play();
    };
    video.onseeked = () => {
      if (ready) paint(Math.floor(video.currentTime * fps + 0.001) - start);
    };
    video.muted = true;
    video.onclick = button.onclick = () => {
      api.onManual?.();
      if (len < 2) return;
      if (video.paused) api.play();
      else api.pause();
    };
    speed.onclick = () => {
      rate = rate === 0.5 ? 1 : rate === 1 ? 0.25 : 0.5;
      video.playbackRate = rate;
      speed.textContent = rate + "×";
    };
    slider.oninput = () => {
      api.onManual?.();
      go(+slider.value, true);
    };
    tracks.onclick = () => {
      show = !show;
      tracks.setAttribute("aria-pressed", String(show));
      const n = last;
      last = -1;
      paint(n);
    };
    const api = {
      use(src, frame, frames, frequency, point = 0, poster = "") {
        const changed = video.getAttribute("src") !== src;
        running = false;
        video.pause();
        ready = !changed && video.readyState > 0;
        last = -1;
        start = frame;
        len = frames;
        fps = frequency;
        slider.max = frames - 1;
        slider.disabled = button.disabled = speed.disabled = frames < 2;
        if (changed) {
          video.preload = "metadata";
          video.poster = poster;
          video.src = src;
        }
        go(point);
        sync();
      },
      play() {
        running = true;
        play();
      },
      pause() {
        running = false;
        video.pause();
        sync();
      },
      seek(n) {
        go(n, true);
      },
      get active() {
        return running;
      },
      get frame() {
        return last;
      },
      get loaded() {
        return ready;
      },
    };
    return api;
  }
  const explanations = {
    rate: [
      "Frame rate",
      "Check the source clock",
      "This recording was captured at 25 frames per second. At that rate, 32 steps would span 1.28 seconds. The 30 Hz pipeline excludes the entire recording before it samples any windows.",
      "25 fps",
      "Required · 30 fps",
      30,
      "The marks compare the two frame rates over one second.",
    ],
    tracking: [
      "Tracks",
      "Check every hand frame",
      "Eleven frames carry an invalid hand flag in this interval. We need a complete track for both hands, including three frames of context before the observation. A failure can occur even when both hands are visible.",
      "11 flagged",
      "Allowed · 0",
      1,
      "Dashed tracks indicate an invalid hand frame.",
    ],
    speed: [
      "Speed",
      "Catch a sudden wrist jump",
      "The estimated right wrist moves more than 22 cm between consecutive frames. This trips the speed check first. The video helps distinguish an abrupt tracking jump from ordinary reaching.",
      "6.74 m/s",
      "Maximum · 2 m/s",
      2,
      "Ring · right wrist. Values are in world coordinates.",
    ],
    geometry: [
      "Geometry",
      "Check finger proportions",
      "The estimated tip segment of the right little finger changes from 16.23 to 24.62 mm in one frame. This 1.52× jump exceeds the permitted ratio between consecutive bone lengths.",
      "1.52×",
      "Range · ⅔–1.5×",
      1.5,
      "Ring · right little finger. Inspect frames 09 and 10.",
    ],
    head: [
      "Translation",
      "Measure the camera shift",
      "The head camera moves 25.65 cm from its initial position. We measure straight-line distance from the observation pose, so small back-and-forth movements do not accumulate.",
      "25.65 cm",
      "Maximum · 20 cm",
      20,
      "Every distance is relative to frame 00.",
    ],
    rotation: [
      "Rotation",
      "Limit viewpoint rotation",
      "Here the camera turns 20.79° relative to the initial view. Its translation stays below 20 cm. The change in orientation alone excludes this window.",
      "20.79°",
      "Maximum · 20°",
      20,
      "The chart shows rotation relative to the initial pose.",
    ],
    idle: [
      "Activity",
      "Keep a supporting hand",
      "The largest displacement of any of the 42 hand keypoints is just 4.82 mm. We reject this window because both hands stay within 5 mm. One moving hand would be enough to pass this check.",
      "4.82 mm",
      "Required · over 5 mm",
      5,
      "Maximum across both hands, relative to frame 00.",
    ],
    kept: [
      "Retained",
      "Pair a caption with 32 actions",
      "This window starts at 21.60 s. The next caption begins at 22.00 s, during the motion. Coverage stays continuous, so the sample keeps the caption active at the observation and all 32 future actions.",
      "32 × 67",
      "58 hand + 9 head values",
      null,
      "Gold line · caption boundary at step 12. Motion continues.",
    ],
  };
  const browser = $("window-browser");
  const steps = $("gate-list");
  const memo = $("gate-chart");
  let initialized = false;
  let which = 0,
    active = stages[0],
    stepPos = 0,
    auto = false,
    manual = motionOff.matches,
    live = false;
  let cursor = null,
    anim = 0,
    prev = 0;
  const viz = controller(
    $("gate-movie"),
    $("gate-play"),
    $("gate-range"),
    $("gate-speed"),
    $("tracks-mode"),
    $("gate-bones"),
    drawStage,
  );
  viz.onManual = () => {
    stopTour();
    manual = true;
  };
  function drawStage(n) {
    const { id, tracks, measure, rate } = active;
    $("frame-number").textContent = (active.t0 + n / rate).toFixed(2) + " s · " + ticks(n);
    if (cursor) {
      const v = cursor.positions[n];
      cursor.pointer.setAttribute("transform", "translate(" + v[0] + "," + v[1] + ")");
      cursor.guide.setAttribute("x1", v[0]);
      cursor.guide.setAttribute("x2", v[0]);
    }
    const reading = {
      rate: () => "25 fps",
      tracking: () => (measure[n] ? "Flagged" : "Valid"),
      speed: () => (n ? measure[n].toFixed(2) + " m/s" : "Start"),
      geometry: () => measure[n].toFixed(2) + " mm",
      head: () => measure[n].toFixed(2) + " cm",
      rotation: () => measure[n].toFixed(2) + "°",
      idle: () => measure[n].toFixed(2) + " mm",
      kept: () => measure[n].toFixed(1) + " mm",
    };
    $("gate-live").textContent = reading[id]();
    if (id === "rate") return null;
    const bad = id === "tracking" && measure[n] > 0;
    const highlight = { speed: [1, 0], geometry: [1, 20] }[id];
    return { points: tracks[n], bad, highlight };
  }
  function plot() {
    const { id, measure, focus, breakIndex } = active;
    const limit = explanations[id][5],
      good = id === "kept";
    memo.replaceChildren();
    const svgEl = svg(
      "svg",
      {
        viewBox: "0 0 350 92",
        role: "img",
        "aria-label": "Measured values over the selected interval",
      },
      memo,
    );
    const path = (d, c, w = 1, extra = {}) =>
      svg("path", { d, stroke: c, "stroke-width": w, ...extra }, svgEl);
    function label(x, y, s, anchor = "start") {
      const el = svg("text", { x, y, "text-anchor": anchor }, svgEl);
      el.textContent = s;
    }
    const xAxis = (pos) => 8 + (pos * 334) / (measure.length - 1);
    const ink = good ? color.green : color.red;
    let values = measure;
    if (id === "geometry") values = measure.map((v, i) => (i ? v / measure[i - 1] : 1));
    const high = Math.max(...values, limit || 0) * 1.08;
    if (!Number.isFinite(high)) throw new Error("Missing numeric chart scale");
    const vertical = (v) => 66 - (v / high) * 56;
    let positions = values.map((v, i) => [xAxis(i), vertical(v)]);
    path("M8 66H342", "#ded3c9");
    if (id === "rate") {
      [25, 30].forEach((hz, i) => {
        const y = i ? 51 : 19;
        path(
          Array.from(
            { length: hz },
            (_, n) => "M" + (8 + (334 * n) / (hz - 1)) + " " + (y - 6) + "v13",
          ).join(""),
          i ? "#b4a18e" : ink,
          3.6,
        );
      });
      positions = measure.map((v, i) => [xAxis(i), 19]);
      label(8, 87, "25 observed");
      label(342, 87, "30 required", "end");
    } else {
      if (id === "tracking") {
        positions.forEach(([x, y], i) =>
          path("M" + x + " 63V" + (measure[i] ? y : 55), measure[i] ? ink : "#a7bca6", 5),
        );
      } else {
        if (limit)
          path("M8 " + vertical(limit) + "H342", "#bc894e", 1.4, { "stroke-dasharray": "4 4" });
        if (good)
          path("M" + xAxis(breakIndex) + " 5V66", "#bd8840", 2, { "stroke-dasharray": "3 4" });
        const d = "M" + positions.map((p) => p.join(",")).join("L");
        path(d + "L342,66L8,66Z", "none", 0, { fill: ink, "fill-opacity": 0.075 });
        path(d, ink, 2.4);
        svg(
          "circle",
          {
            cx: positions[focus][0],
            cy: positions[focus][1],
            r: 3.8,
            fill: ink,
            stroke: "white",
            "stroke-width": 1,
          },
          svgEl,
        );
      }
      label(8, 85, "Observation");
      label(342, 85, good ? "32 future steps" : "1.07 s", "end");
    }
    const guide = svg(
      "line",
      { x1: 8, x2: 8, y1: 6, y2: 67, stroke: "#393027", "stroke-width": 0.85 },
      svgEl,
    );
    const pointer = svg(
      "circle",
      { r: 4.5, fill: "#30271f", stroke: "white", "stroke-width": 1.4 },
      svgEl,
    );
    cursor = { pointer, guide, positions };
    const move = (e) => {
      const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(svgEl.getScreenCTM().inverse());
      const ratio = clamp((pt.x - 8) / 334, 0, 1);
      viz.onManual();
      viz.seek(Math.round(ratio * (measure.length - 1)));
    };
    svgEl.onpointerdown = (e) => {
      svgEl.setPointerCapture(e.pointerId);
      move(e);
    };
    svgEl.onpointermove = (e) => {
      if (svgEl.hasPointerCapture(e.pointerId)) move(e);
    };
  }
  function check(k, play = false, layoutOnly = false) {
    if (!layoutOnly) initialized = true;
    which = (k + stages.length) % stages.length;
    active = stages[which];
    stepPos = 0;
    const [, title, text, value, gate, , hint] = explanations[active.id];
    const kept = active.id === "kept";
    Array.from(steps.children).forEach((b, i) => {
      b.setAttribute("aria-pressed", String(i === which));
      b.classList.toggle("past", i < which);
    });
    $("gate-live-label").textContent = {
      rate: "Capture rate",
      tracking: "Hand flag",
      speed: "Wrist speed",
      geometry: "Tip segment",
      head: "Translation",
      rotation: "Rotation",
      idle: "Displacement",
      kept: "Displacement",
    }[active.id];
    $("gate-step").textContent = kept ? "Final sample" : "Check " + ticks(which + 1) + " / 07";
    $("gate-decision").textContent = kept
      ? "Keep window"
      : active.id === "rate"
        ? "Exclude source"
        : "Exclude window";
    $("gate-decision").classList.toggle("kept", kept);
    $("gate-caption").textContent = title;
    $("gate-detail").textContent = text;
    $("observed").textContent = value;
    $("observed").style.color = kept ? color.green : "";
    $("gate-rule").textContent = gate;
    $("g-hint").textContent = hint;
    $("gate-label").textContent =
      active.id === "rate"
        ? active.source
        : active.source === "Washing a plate"
          ? "At the sink"
          : active.source;
    $("gate-next").querySelector("span").textContent = kept
      ? "Start again"
      : which === stages.length - 2
        ? "View sample"
        : "Next check";
    $("tracks-mode").hidden = $("g-legend").hidden = active.id === "rate";
    $("gate-movie").setAttribute("aria-label", active.source + " · " + title);
    plot();
    if (layoutOnly) {
      drawStage(active.focus);
      return;
    }
    viz.use(
      file(active.id + ".mp4"),
      0,
      active.measure.length,
      active.rate,
      play ? 0 : active.focus,
      file(active.id + ".jpg"),
    );
    manual = !play;
    if (play && live && !document.hidden) viz.play();
  }
  const visit = (n) => {
    stopTour();
    check(n, !motionOff.matches);
  };
  stages.forEach(({ id }, i) => {
    const btn = document.createElement("button");
    btn.setAttribute("aria-label", ticks(i + 1) + " " + explanations[id][0]);
    btn.innerHTML = "<b>" + ticks(i + 1) + "</b>" + explanations[id][0];
    btn.onclick = () => visit(i);
    steps.append(btn);
  });
  $("gate-back").onclick = () => visit(which - 1);
  $("gate-next").onclick = () => visit(which + 1);
  function pauseLoop() {
    cancelAnimationFrame(anim);
    prev = 0;
  }
  function tourTime(t) {
    if (!auto || !live || document.hidden || browser.open) return;
    if (prev && viz.loaded) stepPos += Math.min((t - prev) / 9200, 0.04);
    prev = t;
    if (stepPos >= 1) {
      if (which === stages.length - 1) {
        stopTour();
        return;
      }
      check(which + 1, true);
    }
    steps.style.setProperty("--played", stepPos);
    anim = requestAnimationFrame(tourTime);
  }
  function stopTour() {
    pauseLoop();
    auto = false;
    steps.closest(".gates").classList.remove("walking");
    $("walk-toggle").setAttribute("aria-pressed", "false");
    $("walk-toggle").innerHTML = glyph("play") + "<span>Play walkthrough</span>";
  }
  $("walk-toggle").onclick = () => {
    if (auto) {
      stopTour();
      return;
    }
    auto = true;
    steps.closest(".gates").classList.add("walking");
    $("walk-toggle").setAttribute("aria-pressed", "true");
    $("walk-toggle").innerHTML = glyph("pause") + "<span>Stop walkthrough</span>";
    if (which === stages.length - 1) check(0, true);
    else {
      stepPos = 0;
      manual = false;
    }
    syncStage();
  };
  function syncStage() {
    pauseLoop();
    if (!live || document.hidden || browser.open) {
      viz.pause();
      return;
    }
    if (!manual || auto) viz.play();
    if (auto) anim = requestAnimationFrame(tourTime);
  }
  // Lay out the text and plot before resolving deep links. Fetch footage only on approach.
  check(0, false, true);

  new IntersectionObserver(
    (entries) => {
      live = entries.at(-1).isIntersecting;
      if (!initialized && live) {
        check(0, !motionOff.matches);
      }
      syncStage();
    },
    { rootMargin: "80px 0px", threshold: 0.12 },
  ).observe($("gate-frame"));
  document.addEventListener("visibilitychange", syncStage);

  // One row for every candidate, including endpoints with insufficient context.
  const keys = [
    [
      "Kept",
      "Complete motion window",
      "The tracks pass the numeric checks. The following 32 frames provide motion targets, starting one frame after the observation.",
      "#39775f",
    ],
    [
      "Boundary",
      "Too close to an endpoint",
      "Three context frames before the observation and 32 future frames must be available. This starting point falls too close to an end of the recording.",
      "#897f75",
    ],
    [
      "Track flag",
      "Invalid hand annotation",
      "The source marks at least one frame in the required interval as invalid. This includes the three frames before the observation.",
      "#d93c24",
    ],
    [
      "Displacement",
      "Excessive hand displacement",
      "A hand keypoint moves more than 600 mm from its location at the observation.",
      "#bb7222",
    ],
    [
      "Wrist speed",
      "Wrist speed above the limit",
      "The peak estimated wrist speed exceeds 2 m/s. This is the first failed rule, even if other checks also fail.",
      "#a82638",
    ],
    [
      "Palm rotation",
      "Abrupt change in hand orientation",
      "The angular velocity of a hand frame exceeds 20 radians per second.",
      "#b06550",
    ],
    [
      "Head position",
      "Head translation above the limit",
      "The camera moves more than 20 cm from its position at the observation.",
      "#c67042",
    ],
    [
      "Head rotation",
      "Head rotation above the limit",
      "The angle from the initial camera orientation exceeds 20 degrees.",
      "#9b5948",
    ],
  ];
  const statsLabels = [
    "Invalid frames",
    "Wrist speed",
    "Palm rotation",
    "Hand displacement",
    "Head translation",
    "Head rotation",
  ];
  const units = [" / 36", " m/s", " rad/s", " mm", " cm", "°"];
  let selected = 108;
  const slot = $("audit-select");
  function drawAudit(n) {
    const at = rows[selected] + n;
    const audit = window.recordingAudit;
    $("audit-time").textContent = (at / 30).toFixed(2) + " s";
    let invalid = audit?.bad[at];
    $("audit-flag").textContent = invalid
      ? "Invalid track"
      : n === 0
        ? "Observation"
        : "Step " + ticks(n);
    return { points: audit?.tracks[at], bad: invalid };
  }
  const inspector = controller(
    $("audit-movie"),
    $("audit-play"),
    $("audit-scrub"),
    $("audit-speed"),
    $("audit-tracks"),
    $("audit-bones"),
    drawAudit,
  );
  function select(index, autoplay = true) {
    selected = clamp(index, 0, rows.length - 1);
    slot.value = selected;
    const a = rows[selected],
      status = ledger[selected],
      data = window.recordingAudit;
    const [name, title, why, paint] = keys[status];
    slot.setAttribute(
      "aria-valuetext",
      "Candidate " + (selected + 1) + " of 437, " + (a / 30).toFixed(2) + " seconds, " + name,
    );
    $("audit-prev").disabled = selected === 0;
    $("audit-next").disabled = selected === rows.length - 1;
    $("audit-row").textContent =
      "Window " + (selected + 1) + " / " + rows.length + " · " + (a / 30).toFixed(2) + " s";
    $("audit-outcome").textContent = status ? "Excluded" : "Kept";
    $("audit-outcome").classList.toggle("kept", !status);
    $("audit-reason").textContent = title;
    $("audit-description").textContent = why;
    const metric = [-1, -1, 0, 3, 1, 2, 4, 5][status];
    $("audit-metrics").innerHTML = (data?.stats[selected] || [])
      .map((v, i) => {
        const str = v === null ? "—" : v.toFixed(i === 0 ? 0 : i === 3 ? 1 : 2) + units[i];
        return (
          '<div class="' +
          (i === metric ? "flagged" : "") +
          '"><dt>' +
          statsLabels[i] +
          "</dt><dd>" +
          str +
          "</dd></div>"
        );
      })
      .join("");
    Array.from($("audit-filters").children).forEach((btn, i) =>
      btn.setAttribute("aria-pressed", String(i === status)),
    );
    if (!data) return;
    const length = Math.min(33, data.tracks.length - a);
    inspector.use(file("sink.mp4"), a, length, 30);
    if (autoplay && length > 1 && !motionOff.matches && browser.open) inspector.play();
  }
  [false, true].forEach((detailed) => {
    const parent = $(detailed ? "audit-bars" : "overview-code");
    parent.setAttribute("aria-hidden", "true");
    const fragment = document.createDocumentFragment();
    ledger.forEach((status) => {
      const token = document.createElement("i");
      if (detailed) token.style.backgroundColor = keys[status][3];
      else if (status) token.className = "failed";
      fragment.append(token);
    });
    parent.append(fragment);
  });
  keys.forEach(([short, title, detail, tone], category) => {
    const b = document.createElement("button");
    b.style.setProperty("--key", tone);
    b.title = "Jump to the next " + short.toLowerCase() + " window";
    b.textContent = short + " · " + ledger.filter((k) => k === category).length;
    b.onclick = () => {
      for (let p = 1; p <= ledger.length; p++) {
        const ix = (selected + p) % ledger.length;
        if (ledger[ix] === category) {
          select(ix);
          return;
        }
      }
    };
    $("audit-filters").append(b);
  });
  $("audit-prev").onclick = () => select(selected - 1);
  $("audit-next").onclick = () => select(selected + 1);
  slot.oninput = () => select(Number(slot.value), false);
  slot.onchange = () => select(Number(slot.value));
  let loading = false;
  function open(index = 108) {
    browser.showModal();
    syncStage();
    browser.scrollTop = 0;
    select(index);
    if (window.recordingAudit || loading) return;
    loading = true;
    const data = document.createElement("script");
    data.src = file("recording.js");
    data.onload = () => {
      loading = false;
      if (browser.open) select(selected);
    };
    data.onerror = () => {
      loading = false;
      $("audit-warning").hidden = false;
      $("audit-warning").textContent =
        "The recording could not be loaded. Open the window log below the timeline for the measured values.";
    };
    document.head.append(data);
  }
  $("open-ledger").onclick = () => open();
  $("overview-code").onclick = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    open(Math.floor(((e.clientX - rect.left) / rect.width) * ledger.length));
  };
  $("close-audit").onclick = () => browser.close();
  browser.onclose = () => {
    inspector.pause();
    syncStage();
  };
  browser.onkeydown = (e) => {
    if (e.target.matches("input")) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      select(selected + (e.key === "ArrowRight" ? 1 : -1));
    }
  };
  browser.onclick = (e) => {
    if (e.target !== browser) return;
    const r = browser.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
      browser.close();
  };
})();
