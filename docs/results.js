"use strict";

(() => {
  const byId = (id) => document.getElementById(id);
  const all = (q, within = document) => [...within.querySelectorAll(q)];
  const symbol = (id) => '<svg aria-hidden="true"><use href="#' + id + '"/></svg>';
  const tasks = [
    "Mug hanging",
    "Trash bag lifting",
    "Milk tea packing",
    "Pen capping",
    "Test tube handling",
    "Connector insertion",
  ];
  const hands = ["Wuji", "Allegro", "Inspire", "LEAP", "LinkerHand L20", "Sharpa Wave", "XHand"];
  const settings = ["None", "Equi.", "Inv.", "Full"];
  const metrics = {
    real: {
      name: "Real robot",
      scope: "6 tasks",
      metric: "Paidex RL · Mean success",
      unit: "%",
      deltaUnit: "pp",
      baseline: "π₀.₅",
      summary: "Paidex RL",
      table: 14,
      page: 16,
      intro:
        "Paidex RL averaged 66.7% success versus 10.0% for π₀.₅, a 56.7 percentage point gap. The table also shows the gain from reinforcement learning over Paidex SFT.",
      columns: ["Task", "π₀.₅", "Paidex SFT", "Paidex RL", "RL − SFT (pp)"],
      rows: [
        [tasks[0], 30, 80, 90, "+10"],
        [tasks[1], 0, 50, 70, "+20"],
        [tasks[2], 0, 40, 60, "+20"],
        [tasks[3], 0, 20, 30, "+10"],
        [tasks[4], 10, 60, 70, "+10"],
        [tasks[5], 20, 70, 80, "+10"],
        ["Mean", "10.0", "53.3", "66.7", "+13.3"],
      ],
      text: "Success rates (%) over 10 trials per task and policy. Both supervised policies use 50 demonstrations per task. Paidex RL starts from Paidex SFT and uses additional rollouts and expert corrections. We average task gains before rounding.",
      highlight: [3],
      label: "Policy comparison",
      extra: {
        label: "Demonstration budget",
        table: 13,
        page: 15,
        intro:
          "With ten demonstrations per task, Paidex outperformed π₀.₅ trained with fifty on every task.",
        columns: ["Task", "π₀.₅ · 10", "Paidex · 10", "π₀.₅ · 50", "Paidex · 50"],
        rows: [
          [tasks[0], 0, 40, 30, 80],
          [tasks[1], 0, 30, 0, 50],
          [tasks[2], 0, 20, 0, 40],
          [tasks[3], 0, 10, 0, 20],
          [tasks[4], 0, 30, 10, 60],
          [tasks[5], 10, 40, 20, 70],
          ["Mean", "1.7", "28.3", "10.0", "53.3"],
        ],
        text: "Each column gives full-task success (%) after supervised fine-tuning on 10 or 50 demonstrations per task. Each policy and budget is evaluated over 10 trials per task.",
        highlight: [2, 4],
      },
    },
    hands: {
      name: "HandsOn",
      scope: "Core-50",
      metric: "Mean success",
      unit: "%",
      deltaUnit: "pp",
      baseline: "TouchWAM-preview",
      summary: "Paidex",
      table: 16,
      page: 17,
      source: "https://github.com/TsinghuaC3I/HandsOn/blob/main/docs/leaderboard.md",
      label: "Task categories",
      intro:
        "Paidex completes 50.3% of trials on average and reaches at least 50% success on 25 of the 50 tasks. The largest absolute gain over TouchWAM-preview is 13.2 points on primitive tasks.",
      columns: ["Policy", "Primitive", "Functional", "Contact-rich", "Mean"],
      rows: [
        ["Paidex", "72.0", "41.1", "36.7", "50.3"],
        ["TouchWAM-preview", "58.8", "40.3", "28.4", "43.0"],
        ["FluxVLA-WAM v1.0", "56.7", "32.0", "28.5", "39.3"],
        ["GigaWorld-Policy-0.6", "45.9", "21.9", "24.3", "30.8"],
        ["OpenWAM", "40.8", "23.8", "22.1", "29.1"],
        ["FastWAM", "42.7", "20.2", "15.3", "26.4"],
        ["π₀.₅", "40.4", "14.6", "19.7", "24.9"],
      ],
      text: "Selected policies from Table 16. The three categories cover 17 primitive, 18 functional, and 15 contact-rich tasks. Each of the 50 tasks contributes equally to the mean success rate (%).",
    },
    dex: {
      name: "DexJoCo-X",
      scope: "7 hands",
      metric: "Mean success",
      unit: "%",
      deltaUnit: "pp",
      baseline: "Being-H0.5 · FAAS",
      summary: "Paidex",
      table: 17,
      page: 17,
      source: "https://github.com/dexjoco-x/DexJoCo-X-public/issues/2#issuecomment-6791780058",
      label: "Policy comparison",
      intro:
        "One Paidex checkpoint controls all seven hands. It achieves 83.33% mean success on single-arm tasks and 58.00% on bimanual tasks.",
      columns: ["Policy", "Single-arm", "Bimanual", "Mean"],
      rows: [
        ["Paidex", "83.33", "58.00", "70.67"],
        ["Being-H0.5 · FAAS", "41.90", "41.33", "41.62"],
        ["Being-H0.5 · Native", "43.17", "38.35", "40.76"],
        ["Being-H0.5 · DexLatent", "33.52", "27.08", "30.30"],
        ["π₀.₅ + Ego-Pi", "24.67", "32.29", "28.48"],
      ],
      text: "DexJoCo-X Training v1 success rates (%). Three rounds of 50 trials for each of 42 hand–task pairs give 6,300 trials per method. The baselines use the published Training v1 reruns.",
      extra: {
        label: "By hand",
        table: 18,
        page: 18,
        intro:
          "Paidex has the highest mean on all seven hands for single-arm tasks and six of seven for bimanual tasks. FAAS leads on bimanual tasks with LEAP.",
        columns: [
          "Hand",
          "FAAS · Single",
          "Paidex · Single",
          "FAAS · Bimanual",
          "Paidex · Bimanual",
        ],
        rows: [
          [hands[0], "30.3", "81.3", "38.0", "41.3"],
          [hands[1], "20.3", "74.0", "21.0", "48.0"],
          [hands[2], "58.0", "80.0", "13.0", "54.0"],
          [hands[3], "44.0", "83.3", "38.7", "34.7"],
          [hands[4], "45.0", "90.7", "77.3", "83.3"],
          [hands[5], "45.0", "92.7", "51.3", "74.0"],
          [hands[6], "50.3", "81.3", "50.0", "70.7"],
        ],
        text: "Each cell averages success rates (%) over three tasks. FAAS denotes Being-H0.5 with FAAS. Its hand-specific rates average published integer task values, while the overall comparison uses the original aggregate rates.",
        highlight: [2, 4],
      },
    },
    bench: {
      name: "Bench2Dex",
      scope: "26 tasks",
      metric: "Composite score",
      unit: "",
      deltaUnit: "pts",
      baseline: "DexMan",
      summary: "Paidex",
      table: 19,
      page: 18,
      source: "https://bench2dex.github.io/Bench2Dex-Leaderboard/",
      label: "By condition",
      intro:
        "One Paidex-4B checkpoint covers 26 tasks across 12 arm–hand combinations. It achieves 61.77% mean success and 61.62% success with all perturbations enabled.",
      columns: ["Policy", ...settings, "Mean SR", "Score"],
      rows: [
        ["Paidex", "64.23", "57.69", "63.54", "61.62", "61.77", "72.32"],
        ["DexMan", "55.46", "54.15", "59.54", "56.38", "56.38", "68.72"],
        ["VITRA2-preview", "56.62", "52.92", "58.92", "59.38", "56.96", "68.68"],
        ["HWM-0", "56.46", "59.85", "57.92", "55.54", "57.44", "67.16"],
        ["WorldScape 2.5-Preview", "63.00", "46.85", "48.00", "49.46", "51.83", "66.39"],
        ["GigaWorld-Policy-0.6", "55.38", "48.23", "51.38", "50.46", "51.37", "64.64"],
        ["Phoenix-MWA", "54.15", "38.54", "44.08", "45.62", "45.60", "59.07"],
        ["GR00T N1.7", "39.38", "13.15", "28.46", "27.92", "27.23", "42.13"],
        ["π₀.₅", "35.20", "21.20", "26.80", "26.20", "27.40", "42.05"],
        ["GR00T N1.5", "38.00", "16.30", "24.30", "20.80", "24.90", "40.84"],
      ],
      text: "Selected comparisons from Table 19. None uses the reference scene. Equi. varies layout, Inv. varies visual conditions, and Full combines both. The first five numeric columns show success rates (%). The composite score also accounts for stage completion and efficiency.",
      extra: {
        label: "By embodiment",
        table: 20,
        page: 19,
        intro:
          "The same checkpoint runs on all twelve combinations. The tasks assigned to each combination differ, so these rates reflect both task difficulty and robot design.",
        columns: ["Arm", "Hand", "DexMan", "Paidex"],
        rows: [
          ["UR5", "Schunk", "75.25", "95.50"],
          ["UR5", "RH56DFX", "77.17", "83.00"],
          ["UR5", "RH5DG2", "64.00", "80.17"],
          ["UR5", "Wuji", "86.00", "60.25"],
          ["UR5", "Shadow", "18.75", "27.25"],
          ["xArm7", "LEAP", "82.50", "78.00"],
          ["xArm7", "Ability", "21.50", "43.00"],
          ["Panda", "Allegro", "48.50", "68.50"],
          ["Panda", "Orca", "71.25", "56.00"],
          ["RM65", "Revo2", "25.00", "63.25"],
          ["IIWA7", "Sharpa", "23.50", "25.17"],
          ["JAKA ZU7", "DexHand021", "80.50", "48.00"],
        ],
        text: "Full-task success (%) averaged over the tasks assigned to each arm and hand, with four conditions and 50 trials per task per condition.",
        highlight: [3],
      },
    },
  };

  const physicalOrder = ["hang","lift","pack","cap","uncap","plug"];
  const breakdown = physicalOrder.flatMap((key,index) =>
    stageScores[key].map(([stage, cue, baseline, supervised, policy]) => ({
      key, cue, name:tasks[index], stage, values:[baseline,supervised,policy],
    }))
  );
  const byStage = {
    label: "By stage", table:14, page:16,
    intro:"Reinforcement learning improves 11 of 15 stage success rates. Both versions pack the cup in 60% of trials. The gain comes at the last step, closing the bag.",
    columns:["Task","Stage","π₀.₅","SFT","RL","Gain (pp)"],
    rows:breakdown.map(({name,stage,values}) => {
      const change=values[2]-values[1];
      return [name,stage,...values,change>0?"+"+change:"0"];
    }),
    text:"Rates are percentages over ten trials per policy and task. Gain compares Paidex RL with Paidex SFT. Select a stage to watch a demonstration of that movement.",
    highlight:[4],
  };
  // Real-world improvements are averaged across tasks before rounding (Table 14).
  const keys = Object.keys(metrics);
  function scores(key) {
    const m = metrics[key],
      real = key === "real";
    const score = real ? m.rows.at(-1)[3] : m.rows[0].at(-1);
    const base = real ? m.rows.at(-1)[1] : m.rows[1].at(-1);
    const gain = "+" + (score - base).toFixed(score.split(".")[1].length);
    return { score, gain };
  }
  const plot = (inner) =>
    `<svg class="plot" aria-hidden="true" viewBox="0 0 384 168" xmlns="http://www.w3.org/2000/svg">${inner}</svg>`;
  const txt = (x, y, s, cls = "", align = "middle") =>
    `<text x="${x}" y="${y}" class="${cls}" text-anchor="${align}">${s}</text>`;
  const line = (x, y, X, Y, cls = "guide") =>
    `<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" class="${cls}"/>`;
  const dot = (x, y, r, cls) => `<circle cx="${x}" cy="${y}" r="${r}" class="${cls}"/>`;
  const rect = (x, y, w, h, cls) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="2.5" class="${cls}"/>`;
  const group = (i, tip, inner) =>
    `<g class="point" data-tip="${tip}" style="--step:${i}">${inner}</g>`;
  const keyDot = (x, y, label, cls) =>
    dot(x, y - 4, 4.2, cls) + txt(x + 9, y, label, "key", "start");

  function realPlot(m) {
    const axis = 143,
      scale = 1.08;
    let parts = keyDot(43, 13, "π₀.₅ · 10.0%", "sand") + keyDot(145, 13, "Paidex RL · 66.7%", "primary-fill") + txt(382, 13, "10 trials / task", "tick", "end");
    [0, 50, 100].forEach((v) => {
      const y = axis - v * scale;
      parts += txt(30, y + 4, v + "%", "tick", "end") + line(39, y, 382, y, v ? "guide" : "axis");
    });
    m.rows.slice(0, 6).forEach(([task, pi, , rl], i) => {
      const x = 66.5 + i * 57.2;
      parts += group(
        i,
        `${task} · π₀.₅ ${pi}% → Paidex RL ${rl}% (+${rl - pi} pp)`,
        rect(x - 18, axis - pi * scale, 15, pi * scale, "sand grow") +
          txt(x - 10.5, axis - pi * scale - 6, pi + "%", "value") +
          rect(x + 1, axis - rl * scale, 15, rl * scale, "primary-fill grow") +
          txt(x + 8.5, axis - rl * scale - 6, rl + "%", "value emphasis") +
          txt(x, 162, ["Mug", "Bag", "Milk tea", "Pen", "Tube", "Plug"][i], "category") +
          rect(x - 27, 22, 54, 144, "area"),
      );
    });
    return plot(parts);
  }
  function handsPlot(m) {
    let parts =
      txt(0, 13, "Selected policies", "key", "start") +
      txt(384, 13, "Mean success (%)", "key", "end");
    const max = 60,
      x = 147,
      span = 183;
    m.rows.forEach(([name, p, f, c, mean], i) => {
      let y = 31 + i * 21.4;
      parts += group(
        i,
        `${name} · Primitive ${p}% · Functional ${f}% · Contact-rich ${c}%`,
        txt(0, y + 4.4, name, i === 0 ? "value emphasis" : "category", "start") +
          rect(
            x,
            y - 5.5,
            (mean * span) / max,
            11,
            (i === 0 ? "primary-fill" : i === 1 ? "sand" : "pale") + " sweep",
          ) +
          txt(383, y + 4.4, mean + "%", i === 0 ? "value emphasis" : "value", "end") +
          rect(0, y - 9, 384, 19, "area"),
      );
    });
    return plot(parts);
  }
  function dexPlot(m) {
    const cx = 118,
      cy = 85,
      r = 65;
    const polar = (i, rate = 100) => [
      cx + (Math.sin((i * 2 * Math.PI) / 7) * r * rate) / 100,
      cy - (Math.cos((i * 2 * Math.PI) / 7) * r * rate) / 100,
    ];
    const names = ["Wuji", "Allegro", "Inspire", "LEAP", "LinkerHand", "Sharpa", "XHand"];
    const polygon = (series, cls) =>
      `<polygon points="${series
        .map((p, i) =>
          polar(i, p)
            .map((v) => v.toFixed(2))
            .join(","),
        )
        .join(" ")}" class="${cls}"/>`;
    let parts = [25, 50, 75, 100].map((v) => polygon(Array(7).fill(v), "rings")).join("");
    names.forEach((_, i) => {
      parts += line(cx, cy, ...polar(i), "spoke");
    });
    [2, 4].forEach((col, idx) => {
      parts += polygon(
        m.extra.rows.map((row) => row[col]),
        idx ? "radar dual" : "radar single",
      );
    });
    names.forEach((name, i) => {
      const [x, y] = polar(i, 109);
      const dx = [0, 2, 1, 3, 0, -2, -2][i],
        dy = [-2, 3, 5, 11, 11, 4, 3][i];
      const row = m.extra.rows[i];
      const [ax, ay] = polar(i, row[2]);
      const [bx, by] = polar(i, row[4]);
      parts += group(
        i,
        `${row[0]} · Single-arm ${row[2]}% · Bimanual ${row[4]}%`,
        dot(ax, ay, 3.25, "node primary-fill") +
          dot(bx, by, 3.25, "node gold-fill") +
          txt(x + dx, y + dy, name, "category", i === 0 ? "middle" : i > 3 ? "end" : "start") +
          line(cx, cy, x, y, "hit-ray"),
      );
    });
    parts += line(240, 13, 240, 153, "divider") + txt(260, 155, "Scale 0–100%", "tick", "start");
    [1, 2].forEach((n, i) => {
      const y = i ? 100 : 37;
      parts +=
        keyDot(265, y, i ? "Bimanual" : "Single-arm", i ? "gold-fill" : "primary-fill") +
        txt(
          260,
          y + 29,
          m.rows[0][n] + "%",
          i ? "radar-value ochre" : "radar-value emphasis",
          "start",
        );
    });
    return plot(parts);
  }
  function benchPlot(m) {
    const y = (v) => 139 - (v - 50) * 5.15;
    let parts =
      keyDot(42, 13, "Paidex", "primary-fill") +
      keyDot(117, 13, "DexMan", "sand") +
      txt(382, 13, "Success by condition", "key", "end");
    [50, 55, 60, 65, 70].forEach((v) => {
      parts += line(38, y(v), 382, y(v), "guide") + txt(29, y(v) + 4, v + "%", "tick", "end");
    });
    settings.forEach((v, i) => {
      const a = m.rows[0][i + 1],
        b = m.rows[1][i + 1],
        x = 79 + i * 86;
      parts += group(
        i,
        `${v} · Paidex ${a}% · DexMan ${b}%`,
        line(x, y(a), x, y(b), "dumbbell") +
          dot(x, y(a), 6, "node primary-fill") +
          dot(x, y(b), 5.5, "node sand") +
          txt(x, y(a) - 10, a, "value emphasis") +
          txt(x, y(b) + 18, b, "value") +
          txt(x, 162, v, "category") +
          rect(x - 40, 25, 80, 142, "area"),
      );
    });
    return plot(parts);
  }

  const plots = { real: realPlot, hands: handsPlot, dex: dexPlot, bench: benchPlot };
  const board = byId("scoreboard"),
    tableBrowser = byId("table-browser"),
    details = byId("results-dialog"),
    inspector = byId("result-inspector");
  const markupScore = (key) => {
    const { score, gain } = scores(key),
      m = metrics[key];
    return `<span class="score-row">
     <span class="score-value">${score}<small>${m.unit}</small></span>
     <span class="score-meta"><span class="delta">${gain} ${m.deltaUnit}</span>
     <span class="compare">vs. ${m.baseline}</span></span>
    </span>`;
  };
  const glyph = {
    real: '<path d="M4 20h16M7 20l1.6-6.7M15.4 20l-1.8-5.8M10 9l3-5 6 3-2 4-2-1-2 2M18 10l2 1m0-5 2-1"/><circle cx="11" cy="12" r="3.6"/><circle cx="11" cy="12" r=".7"/>',
    hands:
      '<path d="M6.2 12V5.8a1.45 1.45 0 0 1 2.9 0v5M9.1 7V3.8a1.45 1.45 0 1 1 2.9 0V11m0-5V4.8a1.45 1.45 0 1 1 2.9 0v6.6m0-4a1.45 1.45 0 1 1 2.9 0v7.4A6.6 6.6 0 0 1 11 21.5c-2.4 0-4.1-1-5.7-3.5L2 12.4c-.9-1.7 1.1-3.1 2.4-1.8l3.1 3.3M7.6 14c1.2-1.4 3.8-1.9 5.5-.5"/>',
    dex: '<path d="M12 2l8.8 5v10L12 22l-8.8-5V7L12 2ZM3.2 7l8.8 5 8.8-5M12 12v10M7.6 4.5l8.8 5M7.6 14.5l8.8-5"/>',
    bench: '<path d="M12 3l10 5-10 5L2 8l10-5Zm-9.7 9 9.7 5 9.7-5M2.3 16l9.7 5 9.7-5"/>',
  };
  const titleMark = (key) =>
    `<svg class="suite-symbol" viewBox="0 0 24 24" aria-hidden="true">${glyph[key]}</svg>`;
  function scoreCard(key) {
    const m = metrics[key],
      { score, gain } = scores(key);
    return `<button type="button" data-suite="${key}" class="suite" aria-haspopup="dialog" aria-label="${m.name} · ${m.scope}, ${m.metric} ${score}${m.unit}, ${gain} ${m.deltaUnit} vs. ${m.baseline}. View details">
      <span class="suite-title">${titleMark(key)}<span>${m.name}</span><span class="scope">${m.scope}</span>
      <span class="magnify">${symbol("expand")}</span></span>
      ${markupScore(key)}
      <span class="score-unit">${m.metric}</span>
      <span class="plot-box">${plots[key](m)}<span class="plot-tip" aria-hidden="true" hidden></span></span>
    </button>`;
  }
  board.innerHTML = keys.map(scoreCard).join("");
  const noMotion = matchMedia("(prefers-reduced-motion: reduce)");
  if ("IntersectionObserver" in window && !noMotion.matches) {
    const reveal = new IntersectionObserver(
      (entries) => {
        for (const entry of entries)
          if (entry.isIntersecting) {
            entry.target.classList.add("reveal");
            reveal.unobserve(entry.target);
          }
      },
      { threshold: 0.22 },
    );
    all(".suite", board).forEach((el) => reveal.observe(el));
  }
  let chosen = "real",
    sub = 0;
  function filmLink(m,r,i,j,value) {
    if (chosen!=="real" || r[0]==="Mean") return value;
    const stage = m===byStage;
    if ((stage && j!==1) || (!stage && j!==0)) return value;
    const key=stage?breakdown[i].key:physicalOrder[i];
    const point=stage?breakdown[i].cue:"";
    if (!recordedTrials[key]) return value;
    return '<button class="table-play" type="button" data-movie="'+key+'" data-chapter="'+point+'" aria-label="Watch '+(stage?r[0]+', ':"")+value+'">'+symbol("play")+value+'</button>';
  }
  const makeTable = (m) => {
    const rows = m.rows
      .map((r, i) => {
        const top = m.highlight ? r[0] === "Mean" : i === 0;
        const row=r.map((cell,j) => {
          let value=filmLink(m,r,i,j,cell);
          if (m===byStage && j===1) value='<span class="stage-task">'+r[0]+'</span>'+value;
          if (!j) return '<th scope="row">'+value+'</th>';
          const cls=m.highlight?.includes(j)?"hi":m===byStage&&j===1?"watch-stage":"";
          return '<td class="'+cls+'">'+value+'</td>';
        }).join("");
        return '<tr'+(top?' class="hi"':'')+'>'+row+'</tr>';
      })
      .join("");
    return `<div class="result-table" tabindex="0" role="region" aria-label="Table ${m.table}. ${m.label}">
      <table class="${m===byStage ? "stage-list" : m.columns.length > 4 ? "wider" : ""}" aria-label="${metrics[chosen].name} · ${m.label}">
      <thead><tr>${m.columns.map((col) => `<th scope="col">${col}</th>`).join("")}</tr></thead>
      <tbody>${rows}</tbody></table></div>`;
  };
  function exportCSV(data) {
    const csv = [data.columns, ...data.rows]
      .map((row) =>
        row
          .map((value) => {
            const escaped = String(value).replaceAll('"', '""');
            return '"' + escaped + '"';
          })
          .join(","),
      )
      .join("\r\n");
    const url = URL.createObjectURL(
      new Blob(["\ufeff" + csv + "\r\n"], { type: "text/csv;charset=utf-8" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download =
      "Paidex-" + metrics[chosen].name.replaceAll(" ", "-") + "-table-" + data.table + (data===byStage?"-stages":"") + ".csv";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
  const columnHint = () => {
    for (const table of all(".detail-report .result-table")) {
      const hint = table.previousElementSibling;
      hint.hidden = table.scrollWidth <= table.clientWidth + 1;
      hint.style.visibility = table.scrollLeft > 4 ? "hidden" : "visible";
    }
  };
  window.addEventListener("resize", columnHint);
  function showTable(root, focus = "") {
    const m = metrics[chosen],
      active = sub===2 && chosen==="real" ? byStage : sub && m.extra ? m.extra : m;
    const choice = (key, caption, sel) =>
      `<button type="button" data-choice="${key}" aria-pressed="${sel}">${caption}</button>`;
    const [value, label] =
      sub===2 && chosen==="real"
        ? ["11 / 15", "Stages improved"]
        : sub && chosen === "real"
        ? [m.extra.rows.at(-1)[2] + "%", "Paidex · 10 demos"]
        : sub && chosen === "bench"
          ? [m.rows[0].at(-2) + "%", "Mean success"]
          : [scores(chosen).score + m.unit, m.metric];
    const allTabs = keys.map((key) => choice(key, metrics[key].name, key === chosen)).join("");
    const variants = m.extra
      ? `<div class="subtables" role="group" aria-label="Breakdown">${choice("0", m.label, !sub)}${choice("1", m.extra.label, sub===1)}${chosen==="real"?choice("2",byStage.label,sub===2):""}</div>`
      : "";
    root.innerHTML = `<div class="bench-menu" role="group" aria-label="Choose a benchmark">${allTabs}</div>
      <div class="detail-report" aria-live="polite">
        <div class="detail-title"><h3>${m.name}<span> · ${m.scope}</span></h3><span class="detail-score">${value} <small>${label}</small></span></div>
        <p class="finding">${active.intro}</p>
        ${variants}
        <div class="scroll-hint" hidden>Scroll for more columns →</div>
        ${makeTable(active)}
        <p class="table-desc">${active.text}</p>
      </div>
      <div class="results-actions">
        <a href="Paidex.pdf?v=1a3a69e56b8e#page=${active.page}" target="_blank" rel="noopener">Paper · Table ${active.table} ${symbol("ext")}</a>
        ${m.source ? `<a target="_blank" rel="noopener" href="${m.source}">Benchmark source ${symbol("ext")}</a>` : ""}
        <button type="button" class="save-data"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg>Download CSV</button>
      </div>`;
    byId("result-position").textContent = " / 0" + (keys.indexOf(chosen) + 1);
    all(".table-play",root).forEach(button => {
      button.onclick=()=>{
        const key=button.dataset.movie;
        const position=footage.findIndex(f=>f.key===key);
        const partial=button.dataset.chapter!=="";
        const start=partial?executionNotes[key].cues[Number(button.dataset.chapter)][0]:footage[position].from;
        showFilm(position,true,start);
        if(partial)document.querySelector('#viewer [data-metric="part"]').click();
      };
    });
    root.querySelector(".save-data").onclick = () => exportCSV(active);
    all("[data-choice]", root).forEach((btn) =>
      btn.addEventListener("click", () => {
        const val = btn.dataset.choice;
        if (keys.includes(val)) {
          chosen = val;
          sub = 0;
        } else sub = Number(val);
        showTable(root, val);
      }),
    );
    root.querySelector(".result-table").addEventListener("scroll", columnHint, { passive: true });
    requestAnimationFrame(columnHint);
    if (root === inspector) details.scrollTop = 0;
    if (focus) root.querySelector('[data-choice="' + focus + '"]').focus({ preventScroll: true });
  }

  all(".suite", board).forEach((card) => {
    const tip = card.querySelector(".plot-tip");
    card.addEventListener("pointermove", (event) => {
      if (event.pointerType !== "mouse") return;
      const hit = event.target.closest("[data-tip]");
      tip.hidden = !hit;
      if (hit) tip.textContent = hit.dataset.tip;
    });
    card.addEventListener("pointerleave", () => (tip.hidden = true));
    card.addEventListener("click", () => {
      chosen = card.dataset.suite;
      sub = 0;
      tip.hidden = true;
      showTable(inspector);
      details.showModal();
      details.scrollTop = 0;
    });
  });
  byId("close-result").onclick = () => details.close();
  details.addEventListener("click", (e) => {
    if (e.target !== details) return;
    const r = details.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
      details.close();
  });
  details.addEventListener("keydown", (e) => {
    if (!["ArrowRight", "ArrowLeft"].includes(e.key) || e.target.closest(".result-table")) return;
    e.preventDefault();
    chosen =
      keys[(keys.indexOf(chosen) + (e.key === "ArrowRight" ? 1 : -1) + keys.length) % keys.length];
    sub = 0;
    showTable(inspector, chosen);
  });
  details.addEventListener("close", () => inspector.replaceChildren());
  const viewOptions = all("[data-display]");
  viewOptions.forEach((btn) =>
    btn.addEventListener("click", () => {
      const chartMode = btn.dataset.display === "charts";
      viewOptions.forEach((el) => el.setAttribute("aria-pressed", String(el === btn)));
      board.hidden = !chartMode;
      tableBrowser.hidden = chartMode;
      document.querySelector(".report-key").hidden = !chartMode;
      if (chartMode) tableBrowser.replaceChildren();
      else showTable(tableBrowser);
    }),
  );
})();

(() => {
  const panel = document.getElementById("checkpoints");
  const tabs = [...panel.querySelectorAll("button[data-release]")];
  const rows = [...panel.querySelectorAll("[data-release-group]")];
  function select(name) {
    tabs.forEach(el=>el.setAttribute("aria-pressed", String(el.dataset.release===name)));
    rows.forEach(el=>{el.hidden=el.dataset.releaseGroup!==name;});
  }
  tabs.forEach(btn=>btn.onclick=()=>select(btn.dataset.release));
  document.getElementById("base-models").addEventListener("click",()=>select("base"));
})();
