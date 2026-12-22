/* The beginners' guide: numbers from data/metrics.json, the candidate drawing and the game. */
"use strict";

(() => {
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const fixed = (value, digits) => Number(value).toFixed(digits);
  const count = (value) => Math.round(value).toLocaleString("en-US");
  const pct = (value) => `${Math.round(100 * value)}%`;
  const darkScheme = window.matchMedia("(prefers-color-scheme: dark)");

  function bind(name, text) {
    document.querySelectorAll(`[data-bind="${name}"]`).forEach((node) => {
      node.textContent = text;
    });
  }

  function fillNumbers(metrics) {
    const final = metrics.final;
    const allColumns = metrics.ablation.find((row) => row.name === "XGBoost, all allowed features");
    bind("auc", fixed(final.weighted_auc.value, 3));
    bind("ks", fixed(final.ks.value, 3));
    bind("cvm", fixed(final.cvm.value, 5));
    bind("ks-best", fixed(allColumns.ks, 3));
    bind("auc-best", fixed(allColumns.weighted_auc, 3));
    bind("n-columns", String(metrics.data.files.training.columns));
    bind("n-background", count(metrics.data.files.training.signal_0));
    bind("n-signal", count(metrics.data.files.training.signal_1));
    bind("n-trees", String(metrics.selection.n_trees));
    bind("n-features", String(metrics.selection.final_features.length));
    bind("n-dropped", String(metrics.selection.dropped.length));
    bind("rebuilt-r", fixed(metrics.data.mass_from_other_columns.correlation, 3));
    const half = final.working_points.find((point) => point.signal_efficiency === 0.5);
    bind("per-thousand", String(Math.round(1000 * half.background_efficiency)));
    const tilt = metrics.mass_tilt;
    bind("dira-share", pct(tilt.by_feature[0].gap / tilt.log_odds_gap));
    bind("n-allowed", String(allColumns.n_features));
    const rates = half.pass_rate_by_mass;
    bind("tilt-ratio", fixed(rates.below.value / rates.above.value, 1));
  }

  // Redraw on resize and on a change of colour scheme, but only when the width changed.
  function onResize(container, draw) {
    let lastWidth = 0;
    new ResizeObserver(() => {
      const width = Math.round(container.clientWidth);
      if (width && width !== lastWidth) {
        lastWidth = width;
        draw(false);
      }
    }).observe(container);
    darkScheme.addEventListener("change", () => draw(false));
  }

  function candidateFigure() {
    const root = document.getElementById("fig-event");
    const container = root.querySelector('[data-chart="event"]');
    const buttons = [...root.querySelectorAll("[data-kind]")];
    let tauLike = true;

    function draw(animate) {
      window.EventDisplay.draw(container, {
        seed: 7,
        pointsBack: tauLike,
        commonVertex: tauLike,
        isolated: tauLike,
        color: css(tauLike ? "--sim" : "--real"),
        annotate: true,
        animate,
        title: tauLike ? "A tau-like candidate" : "A background candidate",
      });
    }

    buttons.forEach((button) =>
      button.addEventListener("click", () => {
        tauLike = button.dataset.kind === "signal";
        buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
        draw(true);
      }),
    );
    onResize(container, draw);
  }

  function game() {
    const root = document.getElementById("fig-game");
    const container = root.querySelector('[data-chart="game"]');
    const result = root.querySelector(".game-result");
    const score = root.querySelector(".score");
    const guessButtons = [...root.querySelectorAll("[data-guess]")];
    const next = root.querySelector('[data-action="next"]');
    let round = 0;
    let right = 0;
    let played = 0;
    let current = null;
    let answered = false;

    // Half of the candidates are tau-like; a background candidate fails one, two or all
    // three clues, chosen at random.
    function newCandidate() {
      round += 1;
      const seed = 1000 + round * 37 + Math.floor(Math.random() * 1000);
      if (Math.random() < 0.5) {
        return { seed, tau: true, pointsBack: true, commonVertex: true, isolated: true };
      }
      const clues = [true, true, true];
      const failing = 1 + Math.floor(Math.random() * 3);
      const order = [0, 1, 2].sort(() => Math.random() - 0.5);
      order.slice(0, failing).forEach((i) => {
        clues[i] = false;
      });
      return { seed, tau: false, pointsBack: clues[0], commonVertex: clues[1], isolated: clues[2] };
    }

    function draw(animate) {
      if (!current) return;
      // Before the answer the candidate is drawn in ink, darker than the grey tracks around it.
      const color = answered ? css(current.tau ? "--sim" : "--real") : css("--ink");
      window.EventDisplay.draw(container, {
        ...current,
        color,
        annotate: answered,
        animate,
        title: answered ? (current.tau ? "A tau-like candidate" : "A background candidate") : "A candidate: tau decay or background?",
      });
    }

    function explain() {
      const failed = [];
      if (!current.commonVertex) failed.push("its tracks do not start in one point");
      if (!current.pointsBack) failed.push("it does not point back to the crash");
      if (!current.isolated) failed.push("other tracks run close to it");
      if (current.tau) return "It is tau-like: one common point, pointing back, and alone.";
      if (failed.length === 1) return `It is background: ${failed[0]}.`;
      return `It is background: ${failed.slice(0, -1).join(", ")} and ${failed[failed.length - 1]}.`;
    }

    function start() {
      const fromNext = document.activeElement === next;
      current = newCandidate();
      answered = false;
      guessButtons.forEach((button) => {
        button.disabled = false;
        delete button.dataset.state;
      });
      result.textContent = "Which is it?";
      draw(true);
      if (fromNext) guessButtons[0].focus();
    }

    guessButtons.forEach((button) =>
      button.addEventListener("click", () => {
        if (answered) return;
        answered = true;
        played += 1;
        const guessedTau = button.dataset.guess === "tau";
        const correct = guessedTau === current.tau;
        if (correct) right += 1;
        guessButtons.forEach((b) => {
          b.disabled = true;
          const isAnswer = (b.dataset.guess === "tau") === current.tau;
          if (isAnswer) b.dataset.state = "right";
          else if (b === button) b.dataset.state = "wrong";
        });
        result.textContent = `${correct ? "Right." : "Not this time."} ${explain()}`;
        score.textContent = `${right} of ${played} right`;
        draw(false);
        next.focus();
      }),
    );
    next.addEventListener("click", start);
    onResize(container, () => draw(false));
    start();
  }

  document.addEventListener("DOMContentLoaded", () => {
    candidateFigure();
    game();
    fetch("data/metrics.json")
      .then((response) => {
        if (!response.ok) throw new Error(`${response.url}: ${response.status}`);
        return response.json();
      })
      .then(fillNumbers)
      .catch((error) => {
        const note = document.createElement("p");
        note.className = "load-error";
        note.textContent = "The numbers on this page could not load. Open it through a web server (for example the published site), not as a file from disk.";
        document.querySelector("main").prepend(note);
        console.error(error);
      });
  });
})();
