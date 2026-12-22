/* The interactive figures. All results come from data/metrics.json and data/site_data.json,
   which the pipeline in the repository writes. Physics constants are typed in with a source. */
"use strict";

(() => {
  // Particle Data Group values, used only for orientation lines and the scale figure.
  const TAU_MASS = 1776.9; // MeV
  const PDG = "Particle Data Group, pdg.lbl.gov";

  const darkScheme = window.matchMedia("(prefers-color-scheme: dark)");

  // ---------------------------------------------------------------- small helpers

  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const palette = () => ({
    ink: css("--ink"),
    ink2: css("--ink-2"),
    frame: css("--frame"),
    hairline: css("--hairline"),
    wash: css("--wash"),
    muted: css("--muted"),
    paper: css("--paper"),
    real: css("--real"),
    sim: css("--sim"),
    band: css("--band"),
  });

  const pct = (value, digits = 1) => `${(100 * value).toFixed(digits)}%`;
  const count = (value) => Math.round(value).toLocaleString("en-US");
  const fixed = (value, digits) => Number(value).toFixed(digits);
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function bind(name, text) {
    document.querySelectorAll(`[data-bind="${name}"]`).forEach((node) => {
      node.textContent = text;
    });
  }

  const SUPERSCRIPT = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  function powerOfTen(value) {
    const exponent = Math.log10(value);
    if (Math.abs(exponent - Math.round(exponent)) > 1e-9) return "";
    const rounded = Math.round(exponent);
    if (rounded === 0) return "1";
    return "10" + String(rounded).split("").map((c) => SUPERSCRIPT[c]).join("");
  }

  // Same definition as tau3mu.metrics.weighted_auc, for a curve given as points.
  function weightedAuc(fpr, tpr) {
    const edges = [0, 0.2, 0.4, 0.6, 0.8, 1];
    const weights = [4, 3, 2, 1, 0];
    let area = 0;
    let perfect = 0;
    for (let band = 0; band < weights.length; band += 1) {
      const low = edges[band];
      const high = edges[band + 1];
      let bandArea = 0;
      for (let i = 1; i < fpr.length; i += 1) {
        const h0 = clamp(tpr[i - 1], low, high) - low;
        const h1 = clamp(tpr[i], low, high) - low;
        bandArea += ((h0 + h1) / 2) * (fpr[i] - fpr[i - 1]);
      }
      area += weights[band] * bandArea;
      perfect += weights[band] * (high - low);
    }
    return area / perfect;
  }

  // ---------------------------------------------------------------- tooltip

  const tooltip = document.querySelector(".tooltip");

  function placeTooltip(clientX, clientY) {
    const gap = 14;
    const box = tooltip.getBoundingClientRect();
    let left = clientX + gap;
    let top = clientY + gap;
    if (left + box.width > window.innerWidth - 8) left = clientX - box.width - gap;
    if (top + box.height > window.innerHeight - 8) top = clientY - box.height - gap;
    tooltip.style.left = `${Math.max(8, left)}px`;
    tooltip.style.top = `${Math.max(8, top)}px`;
  }

  function showTooltip(clientX, clientY, build) {
    tooltip.replaceChildren();
    build(tooltip);
    tooltip.hidden = false;
    placeTooltip(clientX, clientY);
  }

  function hideTooltip() {
    tooltip.hidden = true;
  }

  function tipHead(text) {
    return element("div", "head", text);
  }

  function tipRow(value, name, color) {
    const row = element("div", "row");
    if (color) {
      const key = element("span", "line-key");
      key.style.background = color;
      row.append(key);
    }
    row.append(element("span", "value", value));
    if (name) row.append(element("span", "name", name));
    return row;
  }

  // Hover and keyboard focus show the same tooltip.
  // With keyboard = false, the marks are left out of the Tab order: dense charts such as the
  // heatmap would otherwise need hundreds of key presses. Their values are in the tables.
  function attachTooltip(selection, build, keyboard = true) {
    selection
      .on("pointermove", (event, d) => showTooltip(event.clientX, event.clientY, (tip) => build(tip, d)))
      .on("pointerleave", hideTooltip);
    if (!keyboard) return;
    selection
      .attr("tabindex", 0)
      .on("focus", (event, d) => {
        const box = event.currentTarget.getBoundingClientRect();
        showTooltip(box.left + box.width / 2, box.top, (tip) => build(tip, d));
      })
      .on("blur", hideTooltip);
  }

  // Escape closes the tooltip, so that it never hides what is under it.
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") hideTooltip();
  });

  // ---------------------------------------------------------------- plot frame

  function legend(container, items) {
    const row = element("div", "legend");
    items.forEach((item) => {
      const entry = element("span", "legend-item");
      const key = element("span", "legend-key");
      if (item.shape) key.classList.add(item.shape);
      if (item.shape === "dashed" || item.shape === "ring") key.style.borderColor = item.color;
      else key.style.background = item.color;
      entry.append(key, document.createTextNode(item.label));
      row.append(entry);
    });
    container.append(row);
  }

  function newPlot(container, height, margin) {
    // A redraw removes the element under the pointer, so an open tooltip would go stale.
    hideTooltip();
    const width = Math.max(200, container.clientWidth || 600);
    const svg = d3
      .select(container)
      .append("svg")
      .attr("width", width)
      .attr("height", height)
      .attr("viewBox", `0 0 ${width} ${height}`)
      .attr("aria-hidden", "true");
    // A tap on a touch screen sends no pointermove: treat it as one, so the readout shows.
    svg.on("pointerdown", (event) => {
      if (event.pointerType === "mouse" || !event.target.classList.contains("hit")) return;
      event.target.dispatchEvent(new PointerEvent("pointermove", { clientX: event.clientX, clientY: event.clientY, bubbles: true }));
    });
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    return { svg, g, width, iw: width - margin.left - margin.right, ih: height - margin.top - margin.bottom };
  }

  /* A frame in the style of particle-physics plots: a box with ticks pointing inwards on all
     four sides, and the axis titles at the far ends of the axes. */
  function frame(g, x, y, iw, ih, options) {
    const o = options || {};
    // Fewer ticks on small plots, so that their labels never run into each other.
    const xTicks = Math.min(o.xTicks ?? 6, Math.max(2, Math.floor(iw / 70)));
    const yTicks = Math.min(o.yTicks ?? 5, Math.max(2, Math.floor(ih / 45)));
    const bottom = d3.axisBottom(x).tickSizeInner(-6).tickSizeOuter(0).tickPadding(7);
    const top = d3.axisTop(x).tickSizeInner(-4).tickSizeOuter(0).tickFormat("");
    if (o.xLog) {
      bottom.ticks(xTicks).tickFormat(powerOfTen);
      top.ticks(xTicks);
    } else {
      bottom.ticks(xTicks, o.xFormat);
      top.ticks(xTicks);
    }
    if (o.hideXLabels) bottom.tickFormat("");
    g.append("g").attr("transform", `translate(0,${ih})`).call(bottom);
    g.append("g").call(top);
    if (y) {
      const left = d3.axisLeft(y).tickSizeInner(-6).tickSizeOuter(0).tickPadding(7);
      const right = d3.axisRight(y).tickSizeInner(-4).tickSizeOuter(0).tickFormat("");
      if (o.yLog) {
        left.ticks(yTicks).tickFormat(powerOfTen);
        right.ticks(yTicks);
      } else {
        const format = y.tickFormat(yTicks, o.yFormat);
        left.ticks(yTicks).tickFormat((value) => (value === y.domain()[0] ? "" : format(value)));
        right.ticks(yTicks);
      }
      g.append("g").call(left);
      g.append("g").attr("transform", `translate(${iw},0)`).call(right);
    }
    g.append("rect").attr("class", "frame").attr("width", iw).attr("height", ih);
    if (o.xTitle) {
      g.append("text").attr("class", "axis-title").attr("x", iw).attr("y", ih + 34).attr("text-anchor", "end").text(o.xTitle);
    }
    if (o.yTitle) {
      g.append("text")
        .attr("class", "axis-title")
        .attr("transform", `translate(${-(o.yTitleOffset ?? 44)},0) rotate(-90)`)
        .attr("text-anchor", "end")
        .text(o.yTitle);
    }
  }

  // Points of a step histogram: each bin is a flat line between its edges.
  function stepPoints(edges, values) {
    const points = values.map((value, i) => [edges[i], value]);
    points.push([edges[edges.length - 1], values[values.length - 1]]);
    return points;
  }

  function stepLine(x, y) {
    return d3.line().x((p) => x(p[0])).y((p) => y(p[1])).curve(d3.curveStepAfter);
  }

  function stepArea(x, y, base) {
    return d3.area().x((p) => x(p[0])).y0(base).y1((p) => y(p[1])).curve(d3.curveStepAfter);
  }

  function table(container, headers, rows) {
    const wrap = element("div", "table-wrap");
    const tableNode = document.createElement("table");
    const head = document.createElement("thead");
    const headRow = document.createElement("tr");
    headers.forEach((text) => headRow.append(element("th", null, text)));
    head.append(headRow);
    const body = document.createElement("tbody");
    rows.forEach((cells) => {
      const row = document.createElement("tr");
      cells.forEach((text) => row.append(element("td", null, String(text))));
      body.append(row);
    });
    tableNode.append(head, body);
    wrap.append(tableNode);
    container.replaceChildren(wrap);
  }

  function pressOne(buttons, pressed) {
    buttons.forEach((button) => button.setAttribute("aria-pressed", String(button === pressed)));
  }

  // Each figure redraws itself when its box changes size or the colour scheme changes.
  const redrawers = [];
  function onResize(container, draw) {
    let lastWidth = 0;
    const safeDraw = () => {
      try {
        draw();
      } catch (error) {
        container.replaceChildren(element("p", "figure-note", "This figure could not be drawn. Its numbers are in the table below it."));
        console.error(error);
      }
    };
    const observer = new ResizeObserver(() => {
      const width = Math.round(container.clientWidth);
      if (width && width !== lastWidth) {
        lastWidth = width;
        safeDraw();
      }
    });
    observer.observe(container);
    redrawers.push(safeDraw);
  }

  // The bin of a histogram that a value falls into.
  function binOf(edges, value) {
    return clamp(d3.bisectRight(edges, value) - 1, 0, edges.length - 2);
  }
  darkScheme.addEventListener("change", () => redrawers.forEach((draw) => draw()));

  // ---------------------------------------------------------------- Figure 1: event display

  function eventFigure() {
    const root = document.getElementById("fig-event");
    const container = root.querySelector('[data-chart="event"]');
    const list = root.querySelector(".checklist");
    const kindButtons = [...root.querySelectorAll("[data-kind]")];
    let kind = "signal";
    let seed = 7;

    const checks = {
      signal: [
        ["✓", "Points back to the collision", "dira close to 1"],
        ["✓", "Three tracks from one point", "small VertexChi2"],
        ["✓", "No other tracks close by", "isolated"],
      ],
      background: [
        ["✗", "Points away from the collision", "dira further from 1"],
        ["✗", "No common point for the three tracks", "large VertexChi2"],
        ["✗", "Other tracks close by", "not isolated"],
      ],
    };

    function fillChecklist() {
      list.replaceChildren();
      checks[kind].forEach(([mark, text, what]) => {
        const item = element("li");
        const markNode = element("span", "mark", mark);
        markNode.setAttribute("aria-hidden", "true");
        item.append(element("span", "visually-hidden", mark === "✓" ? "Yes: " : "No: "));
        const body = element("span", null, text);
        body.append(element("span", "what", what));
        item.append(markNode, body);
        list.append(item);
      });
    }

    // The drawing itself is shared with the beginners' guide (event.js).
    function draw(animate) {
      const tauLike = kind === "signal";
      window.EventDisplay.draw(container, {
        seed,
        pointsBack: tauLike,
        commonVertex: tauLike,
        isolated: tauLike,
        color: tauLike ? css("--sim") : css("--real"),
        annotate: true,
        animate,
        title: tauLike ? "A tau-like candidate" : "A background candidate",
      });
    }

    kindButtons.forEach((button) =>
      button.addEventListener("click", () => {
        kind = button.dataset.kind;
        pressOne(kindButtons, button);
        fillChecklist();
        draw(true);
      }),
    );
    root.querySelector('[data-action="redraw"]').addEventListener("click", () => {
      seed += 1;
      draw(true);
    });
    fillChecklist();
    let first = true;
    onResize(container, () => {
      draw(first);
      first = false;
    });
  }

  // ---------------------------------------------------------------- Figure 2: orders of magnitude

  function scaleFigure() {
    const container = document.querySelector('[data-chart="scale"]');
    const markers = [
      { value: 1e-40, text: "10⁻⁴⁰ or smaller", short: "SM ≤ 10⁻⁴⁰", name: "Standard Model with neutrino masses", source: "LHCb, arXiv:1409.8548", row: 1 },
      { value: 4.6e-8, text: "4.6 × 10⁻⁸", short: "LHCb limit 4.6 × 10⁻⁸", name: "LHCb Run 1 upper limit, 90% confidence", source: "LHCb, JHEP 02 (2015) 121", row: 0 },
      { value: 0.1739, text: "17.4%", short: "τ → μνν 17.4%", name: "τ → μ ν ν, the ordinary decay into a muon", source: PDG, row: 1 },
    ];
    const room = Math.floor(Math.log10(markers[1].value) - Math.log10(markers[0].value));

    function draw() {
      container.replaceChildren();
      const c = palette();
      const compact = container.clientWidth - 48 < 560;
      const margin = { top: compact ? 72 : 58, right: 24, bottom: 46, left: 24 };
      const { svg, g, iw, ih } = newPlot(container, compact ? 214 : 200, margin);
      // The markers can be reached with the keyboard and carry names, so this chart stays
      // visible to screen readers; its axis does not.
      svg.attr("aria-hidden", null).attr("role", "group").attr("aria-label", "Branching fractions on a logarithmic scale");
      const x = d3.scaleLog().domain([1e-44, 1]).range([0, iw]);

      g.append("rect").attr("x", x(markers[1].value)).attr("width", iw - x(markers[1].value)).attr("height", ih).attr("fill", c.wash);
      // On a phone the shaded band is too narrow for its label; the caption explains it.
      if (!compact) {
        g.append("text")
          .attr("class", "label-quiet")
          .attr("aria-hidden", "true")
          .attr("x", (x(markers[1].value) + iw) / 2)
          .attr("y", ih - 10)
          .attr("text-anchor", "middle")
          .text("excluded for τ → μμμ");
      }

      // The room left for new physics.
      const y0 = ih / 2;
      g.append("line").attr("x1", x(markers[0].value)).attr("x2", x(markers[1].value)).attr("y1", y0).attr("y2", y0).attr("stroke", c.ink2).attr("stroke-width", 1);
      [markers[0].value, markers[1].value].forEach((v) => {
        g.append("line").attr("x1", x(v)).attr("x2", x(v)).attr("y1", y0 - 5).attr("y2", y0 + 5).attr("stroke", c.ink2);
      });
      g.append("text").attr("class", "label").attr("x", (x(markers[0].value) + x(markers[1].value)) / 2).attr("y", y0 - 9).attr("text-anchor", "middle").text(compact ? `${room}+ orders of magnitude` : `at least ${room} orders of magnitude of room for new physics`);

      // "Or smaller": the Standard Model value is an upper estimate.
      g.append("line").attr("x1", x(markers[0].value)).attr("x2", 4).attr("y1", ih * 0.8).attr("y2", ih * 0.8).attr("stroke", c.ink2).attr("stroke-width", 1.5).attr("stroke-dasharray", "6 4");

      // One tick per decade, a label on every fourth.
      const decades = d3.range(-44, 1).map((e) => 10 ** e);
      const axis = d3.axisBottom(x).tickValues(decades).tickSizeInner(-5).tickSizeOuter(0).tickPadding(7).tickFormat((v) => {
        const e = Math.round(Math.log10(v));
        return e % (compact ? 8 : 4) === 0 ? powerOfTen(v) : "";
      });
      g.append("g").attr("aria-hidden", "true").attr("transform", `translate(0,${ih})`).call(axis);
      g.append("g").attr("aria-hidden", "true").call(d3.axisTop(x).tickValues(decades).tickSizeInner(-3).tickSizeOuter(0).tickFormat(""));
      g.append("rect").attr("class", "frame").attr("width", iw).attr("height", ih);
      g.append("text").attr("class", "axis-title").attr("x", iw).attr("y", ih + 34).attr("text-anchor", "end").text("branching fraction");

      const marks = g.selectAll(".marker").data(markers).join("g").attr("class", "marker").attr("transform", (d) => `translate(${x(d.value)},0)`);
      marks.append("line").attr("y1", -8).attr("y2", ih).attr("stroke", c.ink).attr("stroke-width", 1.5);
      marks.append("circle").attr("cy", -8).attr("r", 4).attr("fill", c.ink).attr("stroke", c.paper).attr("stroke-width", 2);
      marks
        .append("text")
        .attr("class", "label")
        .attr("aria-hidden", "true")
        .attr("y", (d, i) => (compact ? [-44, -30, -16][i] : d.row === 0 ? -30 : -16))
        .attr("text-anchor", (d) => (x(d.value) > iw * 0.8 ? "end" : "start"))
        .attr("x", (d) => (x(d.value) > iw * 0.8 ? 6 : -4))
        .text((d) => (compact ? d.short : `${d.name}: ${d.text}`));
      const hits = marks
        .append("rect")
        .attr("class", "hit")
        .attr("x", -12)
        .attr("y", compact ? -54 : -40)
        .attr("width", 24)
        .attr("height", ih + (compact ? 54 : 40))
        .attr("role", "img")
        .attr("aria-label", (d) => `${d.name}: ${d.text}. ${d.source}`);
      attachTooltip(hits, (tip, d) => {
        tip.append(tipRow(d.text, null), tipHead(d.name), element("div", "name", d.source));
      });
    }

    onResize(container, draw);
    table(
      document.querySelector('[data-table="scale"]'),
      ["Decay", "Branching fraction", "Source"],
      markers.map((m) => [m.name, m.text, m.source]),
    );
  }

  // ---------------------------------------------------------------- Figure 3: the shortcut

  function shortcutFigure(site) {
    const root = document.getElementById("fig-shortcut");
    const container = root.querySelector('[data-chart="shortcut"]');
    const data = site.shortcut;
    const buttons = [...root.querySelectorAll("[data-scale]")];
    let logScale = false;
    const gapText = `${Math.round(data.gap[0])}–${Math.round(data.gap[1])} MeV`;

    function draw() {
      container.replaceChildren();
      const c = palette();
      legend(container, [
        { label: "Background (real data)", color: c.real },
        { label: "Signal (simulation)", color: c.sim },
      ]);
      const margin = { top: 16, right: 16, bottom: 46, left: 62 };
      const { g, iw, ih } = newPlot(container, Math.round(clamp(container.clientWidth * 0.55, 260, 360)), margin);
      const edges = data.edges;
      const first = Math.max(0, edges.indexOf(1550));
      const x = d3.scaleLinear().domain([edges[first], edges[edges.length - 1]]).range([0, iw]);
      const top = d3.max([...data.signal, ...data.background]);
      const y = logScale ? d3.scaleLog().domain([0.8, top * 2]).range([ih, 0]).clamp(true) : d3.scaleLinear().domain([0, top * 1.08]).range([ih, 0]);

      g.append("rect").attr("x", x(data.gap[0])).attr("width", x(data.gap[1]) - x(data.gap[0])).attr("height", ih).attr("fill", c.wash);
      [["background", c.real], ["signal", c.sim]].forEach(([name, color]) => {
        const values = data[name].slice(first).map((v) => (logScale ? Math.max(v, 0.8) : v));
        const points = stepPoints(edges.slice(first), values);
        g.append("path").attr("d", stepArea(x, y, ih)(points)).attr("fill", color).attr("fill-opacity", 0.1);
        g.append("path").attr("d", stepLine(x, y)(points)).attr("fill", "none").attr("stroke", color).attr("stroke-width", 2);
      });
      g.append("text").attr("class", "label").attr("x", x(data.gap[0]) - 8).attr("y", 18).attr("text-anchor", "end").text(iw < 480 ? "no background" : `no background between ${gapText}`);

      frame(g, x, y, iw, ih, { xTitle: "mass [MeV]", yTitle: "events per 5 MeV", yLog: logScale, yTitleOffset: 50, xFormat: "d" });

      const hover = g.append("line").attr("class", "hover-line").attr("y1", 0).attr("y2", ih).style("display", "none");
      g.append("rect")
        .attr("class", "hit")
        .attr("width", iw)
        .attr("height", ih)
        .on("pointermove", (event) => {
          const [px] = d3.pointer(event);
          const bin = clamp(Math.floor((x.invert(px) - edges[0]) / 5), first, data.signal.length - 1);
          hover.style("display", null).attr("x1", x(edges[bin] + 2.5)).attr("x2", x(edges[bin] + 2.5));
          showTooltip(event.clientX, event.clientY, (tip) => {
            tip.append(
              tipHead(`${edges[bin]}–${edges[bin + 1]} MeV`),
              tipRow(count(data.background[bin]), "background", c.real),
              tipRow(count(data.signal[bin]), "signal", c.sim),
            );
          });
        })
        .on("pointerleave", () => {
          hover.style("display", "none");
          hideTooltip();
        });
    }

    buttons.forEach((button) =>
      button.addEventListener("click", () => {
        logScale = button.dataset.scale === "log";
        pressOne(buttons, button);
        draw();
      }),
    );
    onResize(container, draw);
    const rows = [];
    data.signal.forEach((s, i) => {
      if (s > 0 || data.background[i] > 0) rows.push([`${data.edges[i]}–${data.edges[i + 1]}`, count(data.background[i]), count(s)]);
    });
    table(root.querySelector('[data-table="shortcut"]'), ["Mass [MeV]", "Background", "Signal"], rows);
  }

  // ---------------------------------------------------------------- Figure 4: the hidden mass

  function hiddenFigure(site) {
    const root = document.getElementById("fig-hidden");
    const container = root.querySelector('[data-chart="hidden"]');
    const { edges, counts } = site.hidden_mass;
    const cells = [];
    counts.forEach((row, j) => row.forEach((value, i) => {
      if (value > 0) cells.push({ i, j, value });
    }));
    const top = d3.max(cells, (d) => d.value);

    function draw() {
      container.replaceChildren();
      const steps = darkScheme.matches
        ? ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
        : ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
      const colour = d3.scaleSequentialLog(d3.interpolateRgbBasis(steps)).domain([1, top]);
      const size = Math.min(container.clientWidth, 470);
      const margin = { top: 12, right: 14, bottom: 100, left: 62 };
      const holder = element("div");
      holder.style.maxWidth = `${size}px`;
      container.append(holder);
      const { svg, g, iw, ih } = newPlot(holder, size - margin.left - margin.right + margin.top + margin.bottom, margin);
      const x = d3.scaleLinear().domain([edges[0], edges[edges.length - 1]]).range([0, iw]);
      const y = d3.scaleLinear().domain([edges[0], edges[edges.length - 1]]).range([ih, 0]);
      const cellW = x(edges[1]) - x(edges[0]);
      const cellH = y(edges[0]) - y(edges[1]);

      const rects = g
        .selectAll(".cell")
        .data(cells)
        .join("rect")
        .attr("x", (d) => x(edges[d.i]) + 0.5)
        .attr("y", (d) => y(edges[d.j + 1]) + 0.5)
        .attr("width", Math.max(cellW - 1, 1))
        .attr("height", Math.max(cellH - 1, 1))
        .attr("fill", (d) => colour(d.value));
      attachTooltip(rects, (tip, d) => {
        tip.append(
          tipRow(count(d.value), "events"),
          element("div", "name", `real mass ${edges[d.i]}–${edges[d.i + 1]} MeV`),
          element("div", "name", `rebuilt mass ${edges[d.j]}–${edges[d.j + 1]} MeV`),
        );
      }, false);

      g.append("line").attr("class", "reference").attr("x1", 0).attr("y1", ih).attr("x2", iw).attr("y2", 0);
      g.append("text").attr("class", "label-quiet").attr("x", 8).attr("y", 18).text("dashed line: rebuilt = real");
      frame(g, x, y, iw, ih, { xTitle: "real mass [MeV]", yTitle: "rebuilt mass p t / L [MeV]", xTicks: 4, yTicks: 4, xFormat: "d", yFormat: "d", yTitleOffset: 48 });

      // Colour scale.
      const gradientId = "hidden-gradient";
      const gradient = svg.append("defs").append("linearGradient").attr("id", gradientId);
      d3.range(0, 1.001, 0.1).forEach((t) => {
        gradient.append("stop").attr("offset", `${t * 100}%`).attr("stop-color", colour(10 ** (t * Math.log10(top))));
      });
      const scaleWidth = Math.min(200, iw);
      const scale = g.append("g").attr("transform", `translate(0,${ih + 52})`);
      scale.append("rect").attr("width", scaleWidth).attr("height", 8).attr("rx", 2).attr("fill", `url(#${gradientId})`);
      const ticks = d3.scaleLog().domain([1, top]).range([0, scaleWidth]);
      [1, 10, 100].filter((v) => v <= top).forEach((v) => {
        scale.append("text").attr("x", ticks(v)).attr("y", 22).attr("text-anchor", "middle").text(v);
      });
      scale.append("text").attr("x", 0).attr("y", 40).text("events per cell");
    }

    onResize(container, draw);
    table(
      root.querySelector('[data-table="hidden"]'),
      ["Real mass [MeV]", "Rebuilt mass [MeV]", "Events"],
      cells.map((d) => [`${edges[d.i]}–${edges[d.i + 1]}`, `${edges[d.j]}–${edges[d.j + 1]}`, count(d.value)]),
    );
  }

  // ---------------------------------------------------------------- Figure 5: ROC and output

  function rocFigure(metrics, site) {
    const root = document.getElementById("fig-roc");
    const rocBox = root.querySelector('[data-chart="roc"]');
    const scoreBox = root.querySelector('[data-chart="scores"]');
    const slider = root.querySelector('[data-input="roc-eff"]');
    const logBox = root.querySelector('[data-input="roc-log"]');
    const output = root.querySelector('[data-out="roc-eff"]');
    const readout = root.querySelector('[data-readout="roc"]');
    const final = site.quality.roc.final;
    const baseline = site.quality.roc.baseline;
    const finalAuc = metrics.final.weighted_auc.value;
    const baselineAuc = metrics.ablation[0].weighted_auc;
    const diagonal = d3.range(0, 1.0001, 0.001);
    const randomAuc = weightedAuc(diagonal, diagonal);

    function workingPoint() {
      const target = Number(slider.value);
      const index = clamp(d3.bisectLeft(final.tpr, target), 0, final.tpr.length - 1);
      return { tpr: final.tpr[index], fpr: final.fpr[index], cut: final.cut[index] };
    }

    function bandWeight(tpr) {
      return [4, 3, 2, 1, 0][clamp(Math.floor(tpr / 0.2), 0, 4)];
    }

    function drawRoc(point) {
      rocBox.replaceChildren();
      const c = palette();
      const logX = logBox.checked;
      legend(rocBox, [
        { label: `Final model, ${fixed(finalAuc, 4)}`, color: c.ink },
        { label: `Baseline, ${fixed(baselineAuc, 4)}`, color: c.ink2 },
        { label: `Coin flip, ${fixed(randomAuc, 3)}`, color: c.ink2, shape: "dashed" },
      ]);
      const margin = { top: 10, right: 34, bottom: 46, left: 54 };
      const width = rocBox.clientWidth;
      const { g, iw, ih } = newPlot(rocBox, Math.round(clamp(width * 0.86, 260, 400)), margin);
      const x = logX ? d3.scaleLog().domain([1e-4, 1]).range([0, iw]).clamp(true) : d3.scaleLinear().domain([0, 1]).range([0, iw]);
      const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);

      [4, 3, 2, 1, 0].forEach((weight, band) => {
        g.append("rect")
          .attr("y", y((band + 1) * 0.2))
          .attr("width", iw)
          .attr("height", y(band * 0.2) - y((band + 1) * 0.2))
          .attr("fill", `rgba(${c.band}, ${0.028 * weight})`);
        g.append("text").attr("class", "label-quiet").attr("x", iw + 6).attr("y", y(band * 0.2 + 0.1) + 4).text(`×${weight}`);
      });

      const keep = (fpr) => (logX ? fpr > 0 : true);
      const line = d3.line().x((p) => x(p[0])).y((p) => y(p[1]));
      const diagonalPoints = (logX ? d3.range(-4, 0.0001, 0.02).map((e) => 10 ** e) : [0, 1]).map((v) => [v, v]);
      g.append("path").attr("class", "reference").attr("d", line(diagonalPoints));
      g.append("path")
        .attr("d", line(baseline.fpr.map((f, i) => [f, baseline.tpr[i]]).filter((p) => keep(p[0]))))
        .attr("fill", "none")
        .attr("stroke", c.ink2)
        .attr("stroke-width", 1.5);
      g.append("path")
        .attr("d", line(final.fpr.map((f, i) => [f, final.tpr[i]]).filter((p) => keep(p[0]))))
        .attr("fill", "none")
        .attr("stroke", c.ink)
        .attr("stroke-width", 2);

      const px = x(Math.max(point.fpr, logX ? 1e-4 : 0));
      const py = y(point.tpr);
      g.append("line").attr("x1", 0).attr("x2", px).attr("y1", py).attr("y2", py).attr("stroke", c.ink2).attr("stroke-width", 1);
      g.append("line").attr("x1", px).attr("x2", px).attr("y1", py).attr("y2", ih).attr("stroke", c.ink2).attr("stroke-width", 1);
      g.append("circle").attr("cx", px).attr("cy", py).attr("r", 5).attr("fill", c.ink).attr("stroke", c.paper).attr("stroke-width", 2);

      frame(g, x, y, iw, ih, { xTitle: "false positive rate (background kept)", yTitle: "true positive rate (signal kept)", xLog: logX, xTicks: logX ? 5 : 5, yTitleOffset: 40 });

      g.append("rect")
        .attr("class", "hit")
        .attr("width", iw)
        .attr("height", ih)
        .on("pointermove", (event) => {
          const [, pyPointer] = d3.pointer(event);
          const target = clamp(y.invert(pyPointer), 0, 1);
          const index = clamp(d3.bisectLeft(final.tpr, target), 0, final.tpr.length - 1);
          showTooltip(event.clientX, event.clientY, (tip) => {
            tip.append(
              tipHead("Final model"),
              tipRow(pct(final.tpr[index]), "of the signal kept"),
              tipRow(pct(final.fpr[index], 2), "of the background kept"),
              tipRow(fixed(final.cut[index], 3), "cut on the output"),
            );
          });
        })
        .on("pointerleave", hideTooltip);
    }

    function drawScores(point) {
      scoreBox.replaceChildren();
      const c = palette();
      legend(scoreBox, [
        { label: "Background (real data)", color: c.real },
        { label: "Signal (simulation)", color: c.sim },
      ]);
      const margin = { top: 10, right: 16, bottom: 46, left: 54 };
      const width = scoreBox.clientWidth;
      const { g, iw, ih } = newPlot(scoreBox, Math.round(clamp(width * 0.86, 260, 400)), margin);
      const edges = site.quality.score_edges;
      const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
      const top = d3.max([...site.quality.signal, ...site.quality.background]);
      const y = d3.scaleLog().domain([0.8, top * 2.5]).range([ih, 0]).clamp(true);

      g.append("rect").attr("x", x(point.cut)).attr("width", iw - x(point.cut)).attr("height", ih).attr("fill", c.wash);
      [["background", c.real], ["signal", c.sim]].forEach(([name, color]) => {
        const points = stepPoints(edges, site.quality[name].map((v) => Math.max(v, 0.8)));
        g.append("path").attr("d", stepArea(x, y, ih)(points)).attr("fill", color).attr("fill-opacity", 0.1);
        g.append("path").attr("d", stepLine(x, y)(points)).attr("fill", "none").attr("stroke", color).attr("stroke-width", 2);
      });
      g.append("line").attr("x1", x(point.cut)).attr("x2", x(point.cut)).attr("y1", 0).attr("y2", ih).attr("stroke", c.ink).attr("stroke-width", 1.5);
      const onLeft = x(point.cut) > iw * 0.55;
      g.append("text")
        .attr("class", "label")
        .attr("x", x(point.cut) + (onLeft ? -6 : 6))
        .attr("y", 16)
        .attr("text-anchor", onLeft ? "end" : "start")
        .text(`cut at ${fixed(point.cut, 3)}`);
      frame(g, x, y, iw, ih, { xTitle: "classifier output", yTitle: "events per bin", yLog: true, yTitleOffset: 40 });

      g.append("rect")
        .attr("class", "hit")
        .attr("width", iw)
        .attr("height", ih)
        .on("pointermove", (event) => {
          const [px] = d3.pointer(event);
          const bin = binOf(edges, x.invert(px));
          showTooltip(event.clientX, event.clientY, (tip) => {
            tip.append(
              tipHead(`output ${fixed(edges[bin], 2)}–${fixed(edges[bin + 1], 2)}`),
              tipRow(count(site.quality.background[bin]), "background", c.real),
              tipRow(count(site.quality.signal[bin]), "signal", c.sim),
            );
          });
        })
        .on("pointerleave", hideTooltip);
    }

    function update() {
      const point = workingPoint();
      output.textContent = pct(Number(slider.value), 0);
      slider.setAttribute("aria-valuetext", `${output.textContent} of the signal kept`);
      drawRoc(point);
      drawScores(point);
      readout.replaceChildren();
      readout.append(
        "A cut at ",
        element("b", null, fixed(point.cut, 3)),
        " keeps ",
        element("b", null, pct(point.tpr)),
        " of the signal and ",
        element("b", null, pct(point.fpr, 2)),
        ` of the background. Here the curve lies in the band that counts ×${bandWeight(point.tpr)}.`,
      );
    }

    slider.addEventListener("input", update);
    logBox.addEventListener("change", update);
    onResize(rocBox, update);

    const rows = d3.range(0.05, 0.951, 0.05).map((target) => {
      const i = clamp(d3.bisectLeft(final.tpr, target), 0, final.tpr.length - 1);
      const j = clamp(d3.bisectLeft(baseline.tpr, target), 0, baseline.tpr.length - 1);
      return [pct(target, 0), pct(final.fpr[i], 2), fixed(final.cut[i], 3), pct(baseline.fpr[j], 2)];
    });
    table(root.querySelector('[data-table="roc"]'), ["Signal kept", "Background kept, final", "Cut, final", "Background kept, baseline"], rows);
    return randomAuc;
  }

  // ---------------------------------------------------------------- Figure 6: column by column

  function featureFigure(metrics, site) {
    const root = document.getElementById("fig-features");
    const container = root.querySelector('[data-chart="features"]');
    const readout = root.querySelector('[data-readout="features"]');
    const buttons = [...root.querySelectorAll("[data-limit]")];
    const distances = metrics.selection.feature_ks;
    const columns = site.allowed_features.map((name) => ({ name, ks: distances[name] })).sort((a, b) => b.ks - a.ks);
    let limit = 0.05;

    function draw() {
      container.replaceChildren();
      const c = palette();
      const rowHeight = 16;
      const margin = { top: 26, right: 30, bottom: 46, left: 136 };
      const { g, iw, ih } = newPlot(container, columns.length * rowHeight + margin.top + margin.bottom, margin);
      const x = d3.scaleLinear().domain([0, d3.max(columns, (d) => d.ks) * 1.08]).range([0, iw]);
      const y = d3.scaleBand().domain(columns.map((d) => d.name)).range([0, ih]).padding(0.3);

      const rows = g.selectAll(".row").data(columns).join("g").attr("transform", (d) => `translate(0,${y(d.name)})`);
      rows
        .append("rect")
        .attr("height", y.bandwidth())
        .attr("width", (d) => Math.max(1, x(d.ks)))
        .attr("rx", 2)
        .attr("fill", (d) => (d.ks < limit ? c.ink : c.muted));
      rows
        .append("text")
        .attr("x", -8)
        .attr("y", y.bandwidth() / 2 + 4)
        .attr("text-anchor", "end")
        .style("fill", (d) => (d.ks < limit ? c.ink : c.ink2))
        .text((d) => d.name);
      const hits = rows.append("rect").attr("class", "hit").attr("x", -margin.left).attr("y", -3).attr("width", iw + margin.left).attr("height", y.bandwidth() + 6);
      attachTooltip(hits, (tip, d) => {
        tip.append(tipRow(fixed(d.ks, 3), d.name), element("div", "name", d.ks < limit ? `kept at the limit ${limit}` : `dropped at the limit ${limit}`));
      }, false);

      g.append("line").attr("class", "reference").attr("x1", x(limit)).attr("x2", x(limit)).attr("y1", -6).attr("y2", ih);
      g.append("text").attr("class", "label").attr("x", x(limit) + 6).attr("y", -10).text(`limit ${limit}`);

      const bottom = d3.axisBottom(x).ticks(6).tickSizeInner(-6).tickSizeOuter(0).tickPadding(7);
      g.append("g").attr("transform", `translate(0,${ih})`).call(bottom);
      g.append("rect").attr("class", "frame").attr("width", iw).attr("height", ih);
      g.append("text").attr("class", "axis-title").attr("x", iw).attr("y", ih + 34).attr("text-anchor", "end").text("KS distance, real against simulated");
    }

    function update() {
      const row = metrics.ablation.find((r) => r.name === `XGBoost, features with KS < ${limit}`);
      readout.replaceChildren();
      if (!row) {
        readout.textContent = `No model was trained with the limit ${limit}: the code stops at the first limit that passes.`;
        draw();
        return;
      }
      readout.append(
        element("b", null, `${row.n_features} columns kept.`),
        " The model on them scores a weighted AUC of ",
        element("b", null, fixed(row.weighted_auc, 4)),
        " and a KS distance of ",
        element("b", null, fixed(row.ks, 3)),
        row.passes ? ": it passes both checks." : ": it fails the agreement check (limit 0.09).",
      );
      draw();
    }

    buttons.forEach((button) =>
      button.addEventListener("click", () => {
        limit = Number(button.dataset.limit);
        pressOne(buttons, button);
        update();
      }),
    );
    onResize(container, update);
    table(
      root.querySelector('[data-table="features"]'),
      ["Column", "KS distance", "Kept at 0.09", "Kept at 0.07", "Kept at 0.05"],
      columns.map((d) => [d.name, fixed(d.ks, 3), ...[0.09, 0.07, 0.05].map((l) => (d.ks < l ? "yes" : "no"))]),
    );
  }

  // ---------------------------------------------------------------- Figure 7: agreement

  function agreementFigure(metrics, site) {
    const root = document.getElementById("fig-agreement");
    const densityBox = root.querySelector('[data-chart="agreement"]');
    const cdfBox = root.querySelector('[data-chart="cdf"]');
    const a = site.agreement;
    const gaps = a.grid.map((_, i) => a.cdf_real[i] - a.cdf_simulated[i]);
    const widest = d3.maxIndex(gaps, (v) => Math.abs(v));

    function drawDensity() {
      densityBox.replaceChildren();
      const c = palette();
      legend(densityBox, [
        { label: "Real control-channel events (weighted)", color: c.real },
        { label: "Simulated control-channel events", color: c.sim },
      ]);
      const margin = { top: 10, right: 16, bottom: 46, left: 54 };
      const { g, iw, ih } = newPlot(densityBox, Math.round(clamp(densityBox.clientWidth * 0.86, 250, 380)), margin);
      const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
      const low = Math.min(0, d3.min([...a.real, ...a.simulated]));
      const y = d3.scaleLinear().domain([low * 1.1, d3.max([...a.real, ...a.simulated]) * 1.08]).range([ih, 0]);
      if (low < 0) g.append("line").attr("x1", 0).attr("x2", iw).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", c.hairline);
      [["real", c.real], ["simulated", c.sim]].forEach(([name, color]) => {
        const points = stepPoints(a.edges, a[name]);
        g.append("path").attr("d", stepArea(x, y, y(0))(points)).attr("fill", color).attr("fill-opacity", 0.1);
        g.append("path").attr("d", stepLine(x, y)(points)).attr("fill", "none").attr("stroke", color).attr("stroke-width", 2);
      });
      frame(g, x, y, iw, ih, { xTitle: "classifier output", yTitle: "density", yTitleOffset: 40 });
      g.append("rect")
        .attr("class", "hit")
        .attr("width", iw)
        .attr("height", ih)
        .on("pointermove", (event) => {
          const [px] = d3.pointer(event);
          const bin = binOf(a.edges, x.invert(px));
          showTooltip(event.clientX, event.clientY, (tip) => {
            tip.append(
              tipHead(`output ${fixed(a.edges[bin], 2)}–${fixed(a.edges[bin + 1], 2)}`),
              tipRow(fixed(a.real[bin], 2), "real", c.real),
              tipRow(fixed(a.simulated[bin], 2), "simulated", c.sim),
            );
          });
        })
        .on("pointerleave", hideTooltip);
    }

    function drawCdf() {
      cdfBox.replaceChildren();
      const c = palette();
      legend(cdfBox, [
        { label: "Real", color: c.real },
        { label: "Simulated", color: c.sim },
      ]);
      const margin = { top: 10, right: 16, bottom: 46, left: 54 };
      const { g, iw, ih } = newPlot(cdfBox, Math.round(clamp(cdfBox.clientWidth * 0.86, 250, 380)), margin);
      const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
      const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
      const line = (values) => d3.line().x((_, i) => x(a.grid[i])).y((v) => y(v))(values);
      g.append("path").attr("d", line(a.cdf_real)).attr("fill", "none").attr("stroke", c.real).attr("stroke-width", 2);
      g.append("path").attr("d", line(a.cdf_simulated)).attr("fill", "none").attr("stroke", c.sim).attr("stroke-width", 2);
      const gx = x(a.grid[widest]);
      g.append("line").attr("x1", gx).attr("x2", gx).attr("y1", y(a.cdf_real[widest])).attr("y2", y(a.cdf_simulated[widest])).attr("stroke", c.ink).attr("stroke-width", 2);
      [a.cdf_real[widest], a.cdf_simulated[widest]].forEach((v) => {
        g.append("line").attr("x1", gx - 5).attr("x2", gx + 5).attr("y1", y(v)).attr("y2", y(v)).attr("stroke", c.ink).attr("stroke-width", 1.5);
      });
      const left = gx > iw * 0.6;
      g.append("text")
        .attr("class", "label")
        .attr("x", gx + (left ? -10 : 10))
        .attr("y", y((a.cdf_real[widest] + a.cdf_simulated[widest]) / 2) + 4)
        .attr("text-anchor", left ? "end" : "start")
        .text(`largest gap: KS = ${fixed(metrics.final.ks.value, 3)}`);
      frame(g, x, y, iw, ih, { xTitle: "classifier output", yTitle: "share at or below", yTitleOffset: 40 });

      const hover = g.append("line").attr("class", "hover-line").attr("y1", 0).attr("y2", ih).style("display", "none");
      g.append("rect")
        .attr("class", "hit")
        .attr("width", iw)
        .attr("height", ih)
        .on("pointermove", (event) => {
          const [px] = d3.pointer(event);
          const i = clamp(Math.round(x.invert(px) * (a.grid.length - 1)), 0, a.grid.length - 1);
          hover.style("display", null).attr("x1", x(a.grid[i])).attr("x2", x(a.grid[i]));
          showTooltip(event.clientX, event.clientY, (tip) => {
            tip.append(
              tipHead(`output ≤ ${fixed(a.grid[i], 3)}`),
              tipRow(pct(a.cdf_real[i]), "real", c.real),
              tipRow(pct(a.cdf_simulated[i]), "simulated", c.sim),
              tipRow(fixed(Math.abs(gaps[i]), 3), "gap"),
            );
          });
        })
        .on("pointerleave", () => {
          hover.style("display", "none");
          hideTooltip();
        });
    }

    onResize(densityBox, drawDensity);
    onResize(cdfBox, drawCdf);
    table(
      root.querySelector('[data-table="agreement"]'),
      ["Output", "Real, density", "Simulated, density"],
      a.real.map((v, i) => [`${fixed(a.edges[i], 2)}–${fixed(a.edges[i + 1], 2)}`, fixed(v, 3), fixed(a.simulated[i], 3)]),
    );
  }

  // ---------------------------------------------------------------- Figure 8: every model

  function ablationFigure(metrics) {
    const root = document.getElementById("fig-ablation");
    const container = root.querySelector('[data-chart="ablation"]');
    const finalName = `XGBoost, features with KS < ${metrics.selection.feature_ks_limit}`;
    const shortNames = {
      "XGBoost, all allowed features": "all allowed columns",
      "XGBoost, all allowed features + SPDhits": "all allowed columns + SPDhits",
    };
    const rows = metrics.ablation.filter((r) => r.name !== "Official baseline").map((r) => ({
      ...r,
      short: shortNames[r.name] || r.name.replace("XGBoost, ", "").replace("features with ", "columns with ").replace("KS < 0.05 + ", "+ "),
      isFinal: r.name === finalName,
    }));
    const labelled = new Set([
      "XGBoost, all allowed features",
      "XGBoost, all allowed features + SPDhits",
      "XGBoost, KS < 0.05 + track_Chi2Dof_min",
      "XGBoost, features with KS < 0.07",
      "XGBoost, features with KS < 0.09",
    ]);

    function draw() {
      container.replaceChildren();
      const c = palette();
      const margin = { top: 14, right: 20, bottom: 46, left: 62 };
      const { g, iw, ih } = newPlot(container, Math.round(clamp(container.clientWidth * 0.62, 280, 380)), margin);
      const x = d3.scaleLinear().domain([0, Math.max(0.12, d3.max(rows, (d) => d.ks) * 1.08)]).nice().range([0, iw]);
      const y = d3.scaleLinear().domain([d3.min(rows, (d) => d.weighted_auc) - 0.003, d3.max(rows, (d) => d.weighted_auc) + 0.003]).range([ih, 0]);

      g.append("rect").attr("x", x(0.09)).attr("width", iw - x(0.09)).attr("height", ih).attr("fill", c.wash);
      g.append("line").attr("class", "reference").attr("x1", x(0.09)).attr("x2", x(0.09)).attr("y1", 0).attr("y2", ih);
      g.append("text").attr("class", "label-quiet").attr("x", x(0.09) + 6).attr("y", ih - 10).text("limit 0.09: fails to the right");

      const dots = g.selectAll(".dot").data(rows).join("g").attr("transform", (d) => `translate(${x(d.ks)},${y(d.weighted_auc)})`);
      dots.filter((d) => d.isFinal).append("circle").attr("r", 9).attr("fill", "none").attr("stroke", c.ink).attr("stroke-width", 1.25);
      dots
        .append("circle")
        .attr("r", 5)
        .attr("fill", (d) => (d.passes ? c.ink : c.paper))
        .attr("stroke", (d) => (d.passes ? c.paper : c.ink))
        .attr("stroke-width", (d) => (d.passes ? 2 : 1.75));
      dots
        .filter((d) => (labelled.has(d.name) && !(iw < 420 && d.name.endsWith("< 0.09"))) || d.isFinal)
        .append("text")
        .attr("class", "label")
        .attr("x", (d) => ((d.isFinal && iw < 420) || d.name.endsWith("< 0.09") ? -12 : x(d.ks) > iw * 0.7 ? -12 : 12))
        .attr("y", (d) => (d.isFinal ? (iw < 420 ? 4 : -12) : 4))
        .attr("text-anchor", (d) => ((d.isFinal && iw < 420) || d.name.endsWith("< 0.09") || x(d.ks) > iw * 0.7 ? "end" : "start"))
        .text((d) => (d.isFinal ? "final model" : d.name.endsWith("< 0.09") ? "KS < 0.09" : d.short));

      frame(g, x, y, iw, ih, { xTitle: iw < 420 ? "KS distance (smaller is better)" : "KS distance, real against simulated (smaller is better)", yTitle: "weighted AUC", yFormat: ".3f", xTicks: 6, yTitleOffset: 50 });

      // Nearest points, because three models sit on top of each other.
      g.append("rect")
        .attr("class", "hit")
        .attr("width", iw)
        .attr("height", ih)
        .on("pointermove", (event) => {
          const [px, py] = d3.pointer(event);
          const distance = (d) => Math.hypot(x(d.ks) - px, y(d.weighted_auc) - py);
          const nearest = d3.min(rows, distance);
          if (nearest > 30) {
            hideTooltip();
            return;
          }
          const close = rows.filter((d) => distance(d) <= nearest + 4);
          showTooltip(event.clientX, event.clientY, (tip) => {
            close.forEach((d) => {
              tip.append(tipHead(d.isFinal ? `${d.short} (final model)` : d.short));
              tip.append(tipRow(fixed(d.weighted_auc, 4), "weighted AUC"), tipRow(fixed(d.ks, 3), d.passes ? "KS, passes" : "KS, fails"));
            });
          });
        })
        .on("pointerleave", hideTooltip);
    }

    onResize(container, draw);
    table(
      root.querySelector('[data-table="ablation"]'),
      ["Model", "Columns", "Weighted AUC", "KS", "KS, other half", "CvM", "Passes both"],
      metrics.ablation.map((r) => [r.name, r.n_features, fixed(r.weighted_auc, 4), fixed(r.ks, 3), fixed(r.ks_other_half, 3), fixed(r.cvm, 5), r.passes ? "yes" : "no"]),
    );
  }

  // ---------------------------------------------------------------- Figure 9: cut and look

  function massCutFigure(metrics, site) {
    const root = document.getElementById("fig-masscut");
    const container = root.querySelector('[data-chart="masscut"]');
    const slider = root.querySelector('[data-input="mass-eff"]');
    const output = root.querySelector('[data-out="mass-eff"]');
    const readout = root.querySelector('[data-readout="masscut"]');
    const buttons = [...root.querySelectorAll("[data-model]")];
    const cuts = site.cuts;
    const edges = cuts.mass_edges;
    const tilt = metrics.mass_tilt.without_top_feature;
    const names = { final: "Final model", without_top_feature: `Without ${tilt.feature}` };
    const aucs = { final: metrics.final.weighted_auc.value, without_top_feature: tilt.weighted_auc };
    let model = "final";
    slider.max = String(cuts.signal_efficiency.length - 1);
    slider.value = String(cuts.signal_efficiency.indexOf(0.5));

    // Wilson score interval at one standard deviation. Unlike rate ± error, it stays inside
    // 0 to 1 and does not shrink to nothing when no event in a bin passes.
    function wilson(passed, total) {
      if (total === 0) return { low: 0, high: 0 };
      const rate = passed / total;
      const factor = 1 / (1 + 1 / total);
      const centre = factor * (rate + 1 / (2 * total));
      const half = factor * Math.sqrt((rate * (1 - rate)) / total + 1 / (4 * total * total));
      return { low: Math.max(0, centre - half), high: Math.min(1, centre + half) };
    }

    function rates(which, index) {
      return cuts.all.map((total, bin) => {
        const passed = cuts[which][index][bin];
        const rate = total > 0 ? passed / total : 0;
        return { bin, total, passed, rate, ...wilson(passed, total) };
      });
    }

    function regionRate(which, index, low, high) {
      let passed = 0;
      let total = 0;
      edges.slice(0, -1).forEach((edge, bin) => {
        if (edge >= low && edges[bin + 1] <= high) {
          passed += cuts[which][index][bin];
          total += cuts.all[bin];
        }
      });
      return passed / total;
    }

    function draw() {
      container.replaceChildren();
      const c = palette();
      const index = Number(slider.value);
      const other = model === "final" ? "without_top_feature" : "final";
      const shown = rates(model, index);
      const compared = rates(other, index);
      legend(container, [
        { label: "Background in the file", color: c.muted, shape: "box" },
        { label: "Passing the cut", color: c.real, shape: "box" },
        { label: `Share passing, ${names[model].toLowerCase()}`, color: c.real, shape: "dot" },
        { label: `${names[other]}, for comparison`, color: c.ink2, shape: "ring" },
      ]);
      const width = container.clientWidth;
      const margin = { top: 10, right: 16, bottom: 46, left: 62 };
      const topHeight = Math.round(clamp(width * 0.2, 120, 170));
      const bottomHeight = Math.round(clamp(width * 0.3, 180, 260));
      const gap = 26;
      const { g, iw } = newPlot(container, margin.top + topHeight + gap + bottomHeight + margin.bottom, margin);
      const x = d3.scaleLinear().domain([edges[0], edges[edges.length - 1]]).range([0, iw]);

      // Top: counts.
      const top = g.append("g");
      const yCount = d3.scaleLinear().domain([0, d3.max(cuts.all) * 1.1]).range([topHeight, 0]);
      const barWidth = x(edges[1]) - x(edges[0]) - 2;
      top.selectAll(".all").data(cuts.all).join("rect").attr("x", (_, i) => x(edges[i]) + 1).attr("width", barWidth).attr("y", (v) => yCount(v)).attr("height", (v) => topHeight - yCount(v)).attr("fill", c.muted);
      top.selectAll(".pass").data(shown).join("rect").attr("x", (d) => x(edges[d.bin]) + 1).attr("width", barWidth).attr("y", (d) => yCount(d.passed)).attr("height", (d) => topHeight - yCount(d.passed)).attr("fill", c.real);
      frame(top, x, yCount, iw, topHeight, { yTitle: "events", yTicks: 3, yTitleOffset: 48, hideXLabels: true });

      // Bottom: share passing, with binomial errors.
      const bottom = g.append("g").attr("transform", `translate(0,${topHeight + gap})`);
      const peak = d3.max([...shown, ...compared], (d) => d.high);
      const yRate = d3.scaleLinear().domain([0, peak * 1.15 || 1]).range([bottomHeight, 0]);
      bottom.append("line").attr("class", "reference").attr("x1", x(TAU_MASS)).attr("x2", x(TAU_MASS)).attr("y1", 0).attr("y2", bottomHeight);
      bottom.append("text").attr("class", "label-quiet").attr("x", x(TAU_MASS) + 6).attr("y", 14).text("τ mass");
      const centre = (d) => x((edges[d.bin] + edges[d.bin + 1]) / 2);
      const drawPoints = (data, filled, color) => {
        const marks = bottom.selectAll(null).data(data).join("g").attr("transform", (d) => `translate(${centre(d)},0)`);
        marks.append("line").attr("y1", (d) => yRate(d.low)).attr("y2", (d) => yRate(d.high)).attr("stroke", color).attr("stroke-width", 1.25);
        marks
          .append("circle")
          .attr("cy", (d) => yRate(d.rate))
          .attr("r", filled ? 4 : 3.5)
          .attr("fill", filled ? color : c.paper)
          .attr("stroke", filled ? c.paper : color)
          .attr("stroke-width", filled ? 1.5 : 1.25);
      };
      drawPoints(compared, false, c.ink2);
      drawPoints(shown, true, c.real);
      frame(bottom, x, yRate, iw, bottomHeight, { xTitle: "mass [MeV]", yTitle: "share passing", yFormat: ".0%", yTicks: 4, yTitleOffset: 48, xFormat: "d" });

      const hover = g.append("line").attr("class", "hover-line").attr("y1", 0).attr("y2", topHeight + gap + bottomHeight).style("display", "none");
      g.append("rect")
        .attr("class", "hit")
        .attr("width", iw)
        .attr("height", topHeight + gap + bottomHeight)
        .on("pointermove", (event) => {
          const [px] = d3.pointer(event);
          const bin = clamp(Math.floor((x.invert(px) - edges[0]) / 10), 0, cuts.all.length - 1);
          hover.style("display", null).attr("x1", x(edges[bin] + 5)).attr("x2", x(edges[bin] + 5));
          showTooltip(event.clientX, event.clientY, (tip) => {
            tip.append(
              tipHead(`${edges[bin]}–${edges[bin + 1]} MeV`),
              tipRow(`${pct(shown[bin].rate)} (${pct(shown[bin].low)}–${pct(shown[bin].high)})`, names[model], c.real),
              tipRow(pct(compared[bin].rate), names[other], c.ink2),
              tipRow(`${count(shown[bin].passed)} of ${count(shown[bin].total)}`, "events passing"),
            );
          });
        })
        .on("pointerleave", () => {
          hover.style("display", "none");
          hideTooltip();
        });

      const low = regionRate(model, index, 1600, 1750);
      const high = regionRate(model, index, 1800, 1950);
      readout.replaceChildren();
      readout.append(
        `${names[model]} (weighted AUC ${fixed(aucs[model], 4)}): `,
        element("b", null, pct(low)),
        " of the background at 1600–1750 MeV passes, and ",
        element("b", null, pct(high)),
        " at 1800–1950 MeV. ",
        high > 0 ? `Low-mass background passes ${fixed(low / high, 1)} times as often.` : "",
      );

      table(
        root.querySelector('[data-table="masscut"]'),
        ["Mass [MeV]", "Events", "Passing", `Share, ${names[model]}`, "1σ interval", `Share, ${names[other]}`],
        shown.map((d, bin) => [`${edges[bin]}–${edges[bin + 1]}`, count(d.total), count(d.passed), pct(d.rate), `${pct(d.low)}–${pct(d.high)}`, pct(compared[bin].rate)]),
      );
    }

    function update() {
      output.textContent = pct(cuts.signal_efficiency[Number(slider.value)], 0);
      slider.setAttribute("aria-valuetext", `${output.textContent} of the signal kept`);
      draw();
    }

    slider.addEventListener("input", update);
    buttons.forEach((button) =>
      button.addEventListener("click", () => {
        model = button.dataset.model;
        pressOne(buttons, button);
        update();
      }),
    );
    onResize(container, update);
  }

  // ---------------------------------------------------------------- Figure 10: the tilt by column

  function tiltFigure(metrics) {
    const root = document.getElementById("fig-tilt");
    const container = root.querySelector('[data-chart="tilt"]');
    const tilt = metrics.mass_tilt;
    const shown = tilt.by_feature.slice(0, 12);
    bind("dira-share", pct(tilt.by_feature[0].gap / tilt.log_odds_gap, 0));

    function draw() {
      container.replaceChildren();
      const c = palette();
      const rowHeight = 22;
      const margin = { top: 10, right: 30, bottom: 46, left: 110 };
      const { g, iw, ih } = newPlot(container, shown.length * rowHeight + margin.top + margin.bottom, margin);
      const extent = d3.extent(shown, (d) => d.gap);
      const x = d3.scaleLinear().domain([Math.min(0, extent[0]) * 1.15, extent[1] * 1.25]).range([0, iw]);
      const y = d3.scaleBand().domain(shown.map((d) => d.feature)).range([0, ih]).padding(0.35);
      const rows = g.selectAll(".row").data(shown).join("g").attr("transform", (d) => `translate(0,${y(d.feature)})`);
      rows
        .append("rect")
        .attr("x", (d) => x(Math.min(0, d.gap)))
        .attr("width", (d) => Math.max(1, Math.abs(x(d.gap) - x(0))))
        .attr("height", y.bandwidth())
        .attr("rx", 2)
        .attr("fill", (_, i) => (i === 0 ? c.ink : c.muted));
      rows.append("text").attr("x", -8).attr("y", y.bandwidth() / 2 + 4).attr("text-anchor", "end").text((d) => d.feature);
      const first = shown[0];
      const topLabel = g
        .append("text")
        .attr("class", "label")
        .attr("x", x(first.gap) + 6)
        .attr("y", y(first.feature) + y.bandwidth() / 2 + 4)
        .text(`+${fixed(first.gap, 3)}, ${pct(first.gap / tilt.log_odds_gap, 0)} of ${fixed(tilt.log_odds_gap, 3)}`);
      // Where the label would run out of the plot, put a short one inside the bar.
      if (x(first.gap) + 6 + topLabel.node().getComputedTextLength() > iw + margin.right - 4) {
        topLabel
          .attr("class", "label-inverse")
          .attr("x", x(first.gap) - 6)
          .attr("text-anchor", "end")
          .text(`+${fixed(first.gap, 3)} (${pct(first.gap / tilt.log_odds_gap, 0)})`);
      }
      g.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", ih).attr("stroke", c.ink2);
      const hits = rows.append("rect").attr("class", "hit").attr("x", -margin.left).attr("width", iw + margin.left).attr("height", y.bandwidth());
      attachTooltip(hits, (tip, d) => tip.append(tipRow(`${d.gap >= 0 ? "+" : ""}${fixed(d.gap, 3)}`, d.feature), element("div", "name", "log-odds, low mass minus high mass")), false);
      const bottom = d3.axisBottom(x).ticks(5).tickSizeInner(-6).tickSizeOuter(0).tickPadding(7);
      g.append("g").attr("transform", `translate(0,${ih})`).call(bottom);
      g.append("rect").attr("class", "frame").attr("width", iw).attr("height", ih);
      g.append("text").attr("class", "axis-title").attr("x", iw).attr("y", ih + 34).attr("text-anchor", "end").text("part of the gap in log-odds");
    }

    onResize(container, draw);
    table(root.querySelector('[data-table="tilt"]'), ["Column", "Part of the gap"], tilt.by_feature.map((d) => [d.feature, fixed(d.gap, 4)]));
  }

  // ---------------------------------------------------------------- Figure 11: efficiency ratio

  function ratioFigure(metrics, site) {
    const root = document.getElementById("fig-ratio");
    const container = root.querySelector('[data-chart="ratio"]');
    const cuts = site.cuts;
    const points = cuts.signal_efficiency
      .map((eff, i) => ({ eff, real: cuts.real[i], simulated: cuts.simulated[i], ratio: cuts.real[i] / cuts.simulated[i] }))
      .filter((d) => d.eff >= 0.1);
    const checked = metrics.final.working_points.map((p) => ({ eff: p.signal_efficiency, ...p.ratio }));

    function draw() {
      container.replaceChildren();
      const c = palette();
      const margin = { top: 14, right: 20, bottom: 46, left: 62 };
      const { g, iw, ih } = newPlot(container, Math.round(clamp(container.clientWidth * 0.55, 240, 340)), margin);
      const x = d3.scaleLinear().domain([0.1, 1]).range([0, iw]);
      const low = d3.min([...points.map((d) => d.ratio), ...checked.map((d) => d.low)]);
      const high = d3.max([...points.map((d) => d.ratio), ...checked.map((d) => d.high)]);
      const y = d3.scaleLinear().domain([low - 0.02, high + 0.02]).range([ih, 0]);
      g.append("line").attr("class", "reference").attr("x1", 0).attr("x2", iw).attr("y1", y(1)).attr("y2", y(1));
      g.append("text").attr("class", "label-quiet").attr("x", 8).attr("y", y(1) - 7).text("1: no difference");
      g.append("path").attr("d", d3.line().x((d) => x(d.eff)).y((d) => y(d.ratio))(points)).attr("fill", "none").attr("stroke", c.ink).attr("stroke-width", 2);
      const marks = g.selectAll(".checked").data(checked).join("g").attr("transform", (d) => `translate(${x(d.eff)},0)`);
      marks.append("line").attr("y1", (d) => y(d.low)).attr("y2", (d) => y(d.high)).attr("stroke", c.ink).attr("stroke-width", 1.5);
      marks.append("line").attr("x1", -5).attr("x2", 5).attr("y1", (d) => y(d.low)).attr("y2", (d) => y(d.low)).attr("stroke", c.ink);
      marks.append("line").attr("x1", -5).attr("x2", 5).attr("y1", (d) => y(d.high)).attr("y2", (d) => y(d.high)).attr("stroke", c.ink);
      marks.append("circle").attr("cy", (d) => y(d.value)).attr("r", 4.5).attr("fill", c.ink).attr("stroke", c.paper).attr("stroke-width", 2);
      frame(g, x, y, iw, ih, { xTitle: "share of the simulated τ signal kept", yTitle: "efficiency real / simulated", xFormat: ".0%", yFormat: ".2f", yTitleOffset: 50 });

      const hover = g.append("line").attr("class", "hover-line").attr("y1", 0).attr("y2", ih).style("display", "none");
      g.append("rect")
        .attr("class", "hit")
        .attr("width", iw)
        .attr("height", ih)
        .on("pointermove", (event) => {
          const [px] = d3.pointer(event);
          const target = x.invert(px);
          const d = points[d3.minIndex(points, (p) => Math.abs(p.eff - target))];
          hover.style("display", null).attr("x1", x(d.eff)).attr("x2", x(d.eff));
          const known = checked.find((p) => Math.abs(p.eff - d.eff) < 1e-9);
          showTooltip(event.clientX, event.clientY, (tip) => {
            tip.append(
              tipHead(`${pct(d.eff, 0)} of the signal kept`),
              tipRow(fixed(d.ratio, 3), known ? `real / simulated, 95% interval ${fixed(known.low, 3)}–${fixed(known.high, 3)}` : "real / simulated"),
              tipRow(pct(d.real), "of the real control-channel events pass"),
              tipRow(pct(d.simulated), "of the simulated ones"),
            );
          });
        })
        .on("pointerleave", () => {
          hover.style("display", "none");
          hideTooltip();
        });
    }

    onResize(container, draw);
    table(
      root.querySelector('[data-table="ratio"]'),
      ["Signal kept", "Real passing", "Simulated passing", "Ratio"],
      points.map((d) => [pct(d.eff, 0), pct(d.real), pct(d.simulated), fixed(d.ratio, 3)]),
    );
  }

  // ---------------------------------------------------------------- Figure 12: SHAP

  function shapFigure(metrics) {
    const root = document.getElementById("fig-shap");
    const container = root.querySelector('[data-chart="shap"]');
    const shown = metrics.shap.slice(0, 15);

    function draw() {
      container.replaceChildren();
      const c = palette();
      const rowHeight = 22;
      const margin = { top: 10, right: 40, bottom: 46, left: 110 };
      const { g, iw, ih } = newPlot(container, shown.length * rowHeight + margin.top + margin.bottom, margin);
      const x = d3.scaleLinear().domain([0, d3.max(shown, (d) => d.mean_abs_shap) * 1.12]).range([0, iw]);
      const y = d3.scaleBand().domain(shown.map((d) => d.feature)).range([0, ih]).padding(0.35);
      const rows = g.selectAll(".row").data(shown).join("g").attr("transform", (d) => `translate(0,${y(d.feature)})`);
      rows.append("rect").attr("width", (d) => x(d.mean_abs_shap)).attr("height", y.bandwidth()).attr("rx", 2).attr("fill", c.ink);
      rows.append("text").attr("x", -8).attr("y", y.bandwidth() / 2 + 4).attr("text-anchor", "end").text((d) => d.feature);
      rows.filter((_, i) => i < 3).append("text").attr("class", "label").attr("x", (d) => x(d.mean_abs_shap) + 6).attr("y", y.bandwidth() / 2 + 4).text((d) => fixed(d.mean_abs_shap, 2));
      const hits = rows.append("rect").attr("class", "hit").attr("x", -margin.left).attr("width", iw + margin.left).attr("height", y.bandwidth());
      attachTooltip(hits, (tip, d) => tip.append(tipRow(fixed(d.mean_abs_shap, 3), d.feature), element("div", "name", "mean |SHAP value|, log-odds")), false);
      const bottom = d3.axisBottom(x).ticks(5).tickSizeInner(-6).tickSizeOuter(0).tickPadding(7);
      g.append("g").attr("transform", `translate(0,${ih})`).call(bottom);
      g.append("rect").attr("class", "frame").attr("width", iw).attr("height", ih);
      g.append("text").attr("class", "axis-title").attr("x", iw).attr("y", ih + 34).attr("text-anchor", "end").text("mean |SHAP value| (log-odds)");
    }

    onResize(container, draw);
    table(root.querySelector('[data-table="shap"]'), ["Column", "Mean |SHAP value|"], metrics.shap.map((d) => [d.feature, fixed(d.mean_abs_shap, 3)]));
  }

  // ---------------------------------------------------------------- quizzes

  function quiz(name, correct, explain) {
    const box = document.querySelector(`[data-quiz="${name}"]`);
    const result = box.querySelector(".quiz-result");
    const buttons = [...box.querySelectorAll("[data-answer]")];
    buttons.forEach((button) =>
      button.addEventListener("click", () => {
        const right = button.dataset.answer === correct;
        buttons.forEach((b) => {
          if (b.dataset.answer === correct) b.dataset.state = "right";
          else if (b === button) b.dataset.state = "wrong";
          else delete b.dataset.state;
        });
        result.textContent = `${right ? "Right." : "Not quite."} ${explain}`;
      }),
    );
  }

  // ---------------------------------------------------------------- start

  function start(metrics, site) {
    const final = metrics.final;
    bind("auc", fixed(final.weighted_auc.value, 4));
    bind("ks", fixed(final.ks.value, 3));
    bind("cvm", fixed(final.cvm.value, 5));
    bind("n-background", count(metrics.data.files.training.signal_0));
    bind("n-signal", count(metrics.data.files.training.signal_1));
    bind("rebuilt-r", fixed(metrics.data.mass_from_other_columns.correlation, 3));
    bind("negative-share", pct(metrics.data.negative_weight_share, 0));
    bind("baseline-auc", fixed(metrics.ablation[0].weighted_auc, 3));
    bind("n-allowed", String(site.allowed_features.length));
    bind("n-features", String(metrics.selection.final_features.length));

    const figures = [
      () => eventFigure(),
      () => scaleFigure(),
      () => shortcutFigure(site),
      () => hiddenFigure(site),
      () => rocFigure(metrics, site),
      () => featureFigure(metrics, site),
      () => agreementFigure(metrics, site),
      () => ablationFigure(metrics),
      () => massCutFigure(metrics, site),
      () => tiltFigure(metrics),
      () => ratioFigure(metrics, site),
      () => shapFigure(metrics),
    ];
    figures.forEach((init) => {
      try {
        init();
      } catch (error) {
        console.error(error);
      }
    });
    const diagonal = d3.range(0, 1.0001, 0.001);
    const randomAuc = weightedAuc(diagonal, diagonal);

    quiz(
      "random",
      "0.7",
      `Your browser just computed it with the challenge’s formula: ${fixed(randomAuc, 3)}. A random guess keeps as much background as signal, so its ROC curve is the diagonal, and the diagonal fills most of the heavily weighted bottom band.`,
    );
    const share = metrics.data.negative_weight_share;
    quiz(
      "weights",
      share > 0.5 ? "high" : share > 0.15 ? "mid" : "low",
      `${pct(share, 0)} of them. Most events in the control-channel sample are background, and the negative weights subtract it, so that the weighted sample describes the real decays alone.`,
    );
  }

  function fail(error) {
    const note = element(
      "p",
      "load-error",
      "The figures could not load their data. Open this page through a web server (for example the published site), not as a file from disk.",
    );
    document.querySelector("main").prepend(note);
    console.error(error);
  }

  document.addEventListener("DOMContentLoaded", () => {
    Promise.all([fetch("data/metrics.json"), fetch("data/site_data.json")])
      .then((responses) => {
        responses.forEach((response) => {
          if (!response.ok) throw new Error(`${response.url}: ${response.status}`);
        });
        return Promise.all(responses.map((response) => response.json()));
      })
      .then(([metrics, site]) => {
        try {
          start(metrics, site);
        } catch (error) {
          console.error(error);
        }
      }, fail);
  });
})();
