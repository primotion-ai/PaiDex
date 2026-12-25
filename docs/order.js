"use strict";

(() => {
  const panel = document.getElementById("prompt-order");
  const fields = document.getElementById("order-fields");
  const button = document.getElementById("reorder");
  const original = Array.from(fields.children);
  const order = [original[2], original[0], original[1]];
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const scores = document.getElementById("order-scores");
  const switches = Array.from(panel.querySelectorAll("[data-score]"));

  button.addEventListener("click", () => {
    const isReordered = button.getAttribute("aria-pressed") !== "true";
    const tops = original.map(el => el.getBoundingClientRect().top);
    original.forEach(el => el.getAnimations?.().forEach(effect => effect.cancel()));
    fields.replaceChildren(...(isReordered ? order : original));
    button.setAttribute("aria-pressed", String(isReordered));
    button.querySelector("span").textContent = isReordered ? "Restore order" : "Reorder prompt";
    if (!reduceMotion.matches) {
      original.forEach((el, i) => {
        const y = tops[i] - el.getBoundingClientRect().top;
        el.animate?.([
          { transform: "translateY(" + y + "px)" },
          { transform: "translateY(0)" }
        ], { duration: 510, easing: "cubic-bezier(.23,.86,.23,1)" });
      });
    }
  });

  // Table 5. Rows are training order. Columns are inference order.
  const measurements = {
    target: [[25.57, 10.61], [23.94, 22.21]],
    hand: [[55.34, 45.21], [53.18, 54.34]]
  };

  function select(metric) {
    switches.forEach(b => b.setAttribute("aria-pressed", String(metric === b.dataset.score)));
    const stats = measurements[metric];
    const deltas = [];
    const labels = ["Fixed", "Shuffled"];
    const metricLabel = metric === "target" ? "Target selection" : "Hand selection";
    scores.innerHTML = stats.map(([fixed, shuffled], i) => {
      const difference = shuffled - fixed;
      const value = Math.abs(difference).toFixed(2);
      deltas.push(value);
      const delta = (difference > 0 ? "+" : "−") + value;
      const text = labels[i] + " training order. " + metricLabel + " with fixed prompts " +
        fixed.toFixed(2) + "%, with shuffled prompts " + shuffled.toFixed(2) + "%. Change " + delta + " percentage points.";
      return '<div class="order-row" role="img" aria-label="' + text + '">' +
        "<strong>" + labels[i] + "</strong>" +
        [fixed, shuffled].map((rate, j) =>
          '<span><small>' + labels[j] + " prompt</small>" + rate.toFixed(2) +
          '%<i style="--width:' + rate / 60 * 100 + '%"></i></span>'
        ).join("") +
        '<b><small>Change</small>' + delta + " pt</b></div>";
    }).join("");
    document.getElementById("order-outcome").textContent = metric === "target"
      ? "With fixed-order training, shuffling the prompt costs " + deltas[0] +
        " percentage points. Randomizing the order during training reduces that drop to " + deltas[1] + " points."
      : "When we shuffle the prompt, hand selection falls by " + deltas[0] +
        " percentage points after fixed-order training and rises by " + deltas[1] + " points after shuffled training.";
  }

  function deepLink() {
    if (location.hash === "#prompt-order") panel.open = true;
  }
  switches.forEach(b => b.addEventListener("click", () => select(b.dataset.score)));
  select("target");
  deepLink();
  window.addEventListener("hashchange", deepLink);
})();
