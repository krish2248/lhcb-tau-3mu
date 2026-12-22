/* A schematic event display, shared by the interactive paper (Figure 1) and the beginners'
   guide. It is a drawing, not data: it shows the three clues the classifier relies on most. */
"use strict";

window.EventDisplay = (() => {
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let drawings = 0;

  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

  // A small seeded random generator, so that the same seed always draws the same event.
  function seeded(seed) {
    let state = seed >>> 0;
    return () => {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // A slightly bent track from (x0, y0), as far as the right edge or the top or bottom.
  function track(x0, y0, angle, bend, width, height) {
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    let length = (width * 0.975 - x0) / Math.max(cos, 0.05);
    if (sin > 0.001) length = Math.min(length, (height - 6 - y0) / sin);
    if (sin < -0.001) length = Math.min(length, (6 - y0) / sin);
    const x1 = x0 + length * cos - bend * length * 0.12 * sin;
    const y1 = y0 + length * sin + bend * length * 0.12 * cos;
    const cx = x0 + (length / 2) * cos;
    const cy = y0 + (length / 2) * sin;
    return `M${x0},${y0} Q${cx},${cy} ${x1},${y1}`;
  }

  // Whether a track (a quadratic curve written by track()) passes through the cone.
  function entersCone(path, vertex, low, high, length) {
    const [x0, y0, cx, cy, x1, y1] = path.match(/-?[\d.]+(?:e-?\d+)?/g).map(Number);
    for (let t = 0; t <= 1; t += 0.005) {
      const x = (1 - t) ** 2 * x0 + 2 * t * (1 - t) * cx + t * t * x1 - vertex.x;
      const y = (1 - t) ** 2 * y0 + 2 * t * (1 - t) * cy + t * t * y1 - vertex.y;
      const angle = Math.atan2(y, x);
      if (Math.hypot(x, y) <= length + 2 && angle >= low - 0.01 && angle <= high + 0.01) return true;
    }
    return false;
  }

  function animate(paths) {
    if (reducedMotion.matches) return;
    paths.forEach((path) => {
      const length = path.getTotalLength();
      path.style.strokeDasharray = `${length}`;
      path.style.strokeDashoffset = `${length}`;
    });
    requestAnimationFrame(() =>
      requestAnimationFrame(() =>
        paths.forEach((path, i) => {
          path.classList.add("drawing");
          path.style.transitionDelay = `${i * 40}ms`;
          path.style.strokeDashoffset = "0";
        }),
      ),
    );
  }

  /**
   * Draw one candidate into the container, replacing what was there.
   *
   * options.seed          number, picks the random details
   * options.pointsBack    the candidate's momentum points back to the collision
   * options.commonVertex  its three tracks start in one point
   * options.isolated      no other tracks run close to its tracks
   * options.color         colour of the candidate's tracks
   * options.annotate      write the clues next to the drawing
   * options.animate       draw the tracks in one after the other
   * options.title         accessible name of the drawing
   */
  function draw(container, options) {
    const o = options;
    drawings += 1;
    container.replaceChildren();
    const ink = css("--ink");
    const paper = css("--paper");
    const width = Math.max(200, container.clientWidth);
    const compact = width < 700;
    const height = Math.round(clamp(width * 0.46, 230, 400));
    const svg = d3.select(container).append("svg").attr("width", width).attr("height", height).attr("role", "img");
    svg.append("title").text(o.title || "A schematic candidate");
    const arrowId = `arrow-${drawings}`;
    svg
      .append("defs")
      .append("marker")
      .attr("id", arrowId)
      .attr("viewBox", "0 0 10 10")
      .attr("refX", 9)
      .attr("refY", 5)
      .attr("markerWidth", 7)
      .attr("markerHeight", 7)
      .attr("orient", "auto-start-reverse")
      .append("path")
      .attr("d", "M0,0 L10,5 L0,10 z")
      .attr("fill", ink);

    const pv = { x: width * 0.1, y: height * 0.58 };
    const eventRandom = seeded(o.seed * 9973);
    const candidateRandom = seeded(o.seed * 7919 + 1);

    // Beam line and tracking stations, only for orientation.
    svg.append("line").attr("class", "beam").attr("x1", 0).attr("x2", width).attr("y1", pv.y).attr("y2", pv.y);
    [0.8, 0.865, 0.93].forEach((share) => {
      svg.append("line").attr("class", "station").attr("x1", width * share).attr("x2", width * share).attr("y1", 10).attr("y2", height - 10);
    });

    // The geometry of the candidate and of the isolation cone around its tracks.
    const flightAngle = (candidateRandom() - 0.5) * 0.18 - 0.1;
    const flight = width * 0.2;
    const vertex = { x: pv.x + flight * Math.cos(flightAngle), y: pv.y + flight * Math.sin(flightAngle) };
    const momentumAngle = o.pointsBack
      ? flightAngle + (candidateRandom() - 0.5) * 0.012
      : flightAngle - (0.24 + candidateRandom() * 0.1);
    const spreads = [-0.17, 0.02, 0.16].map((s) => s + (candidateRandom() - 0.5) * 0.05);
    const charges = [-1, 1, -1];

    const coneLow = momentumAngle + Math.min(...spreads) - 0.07;
    const coneHigh = momentumAngle + Math.max(...spreads) + 0.07;
    const coneLength = width * 0.34;
    // The rest of the event: tracks from the collision that have nothing to do with the candidate.
    const otherPaths = [];
    const others = 10 + Math.floor(eventRandom() * 5);
    for (let i = 0; i < others; i += 1) {
      const backwards = i < 2;
      const angle = backwards ? Math.PI + (eventRandom() - 0.5) * 0.9 : (eventRandom() - 0.5) * 1.3;
      const bend = (eventRandom() - 0.5) * 0.8;
      let path;
      if (backwards) {
        const length = width * 0.07 * (0.6 + eventRandom());
        path = `M${pv.x},${pv.y} L${pv.x + length * Math.cos(angle)},${pv.y + length * Math.sin(angle)}`;
      } else {
        path = track(pv.x, pv.y, angle, bend, width, height);
        // Only the tracks drawn on purpose below may enter the cone, so that the picture
        // always agrees with the isolation clue.
        if (entersCone(path, vertex, coneLow, coneHigh, coneLength)) continue;
      }
      otherPaths.push(svg.append("path").attr("class", "track-other").attr("d", path).node());
    }

    svg
      .append("path")
      .attr("class", "cone")
      .attr(
        "d",
        `M${vertex.x},${vertex.y} L${vertex.x + coneLength * Math.cos(coneLow)},${vertex.y + coneLength * Math.sin(coneLow)} ` +
          `A${coneLength},${coneLength} 0 0 1 ${vertex.x + coneLength * Math.cos(coneHigh)},${vertex.y + coneLength * Math.sin(coneHigh)} Z`,
      );
    svg.append("line").attr("class", "flight").attr("x1", pv.x).attr("y1", pv.y).attr("x2", vertex.x).attr("y2", vertex.y);

    const candidatePaths = [];
    const starts = [];
    spreads.forEach((spread, i) => {
      let start = vertex;
      if (!o.commonVertex) {
        const offset = width * 0.016;
        start = {
          x: vertex.x + (i - 1) * offset * 0.9 + (candidateRandom() - 0.5) * offset * 0.4,
          y: vertex.y + (i - 1) * offset * 1.1 + (candidateRandom() - 0.5) * offset * 0.4,
        };
      }
      starts.push(start);
      const bend = charges[i] * (o.commonVertex ? 0.22 : 0.15 + candidateRandom() * 0.2);
      candidatePaths.push(
        svg.append("path").attr("class", "track candidate").attr("stroke", o.color).attr("d", track(start.x, start.y, momentumAngle + spread, bend, width, height)).node(),
      );
    });

    const nearPaths = [];
    if (!o.isolated) {
      for (let i = 0; i < 3; i += 1) {
        const start = { x: vertex.x - width * 0.02 + candidateRandom() * width * 0.05, y: vertex.y + (candidateRandom() - 0.5) * height * 0.06 };
        const angle = momentumAngle + spreads[i] + (candidateRandom() - 0.5) * 0.09;
        nearPaths.push(svg.append("path").attr("class", "track-near").attr("d", track(start.x, start.y, angle, (candidateRandom() - 0.5) * 0.6, width, height)).node());
      }
    }

    // Pointing: the line from the collision through the decay point, and the momentum.
    const extension = width * 0.2;
    svg
      .append("line")
      .attr("class", "extension")
      .attr("x1", vertex.x)
      .attr("y1", vertex.y)
      .attr("x2", vertex.x + extension * Math.cos(flightAngle))
      .attr("y2", vertex.y + extension * Math.sin(flightAngle));
    const arrow = width * 0.15;
    svg
      .append("line")
      .attr("class", "momentum")
      .attr("x1", vertex.x)
      .attr("y1", vertex.y)
      .attr("x2", vertex.x + arrow * Math.cos(momentumAngle))
      .attr("y2", vertex.y + arrow * Math.sin(momentumAngle))
      .attr("marker-end", `url(#${arrowId})`);
    if (!o.pointsBack) {
      const radius = width * 0.1;
      svg
        .append("path")
        .attr("class", "angle-arc")
        .attr(
          "d",
          `M${vertex.x + radius * Math.cos(flightAngle)},${vertex.y + radius * Math.sin(flightAngle)} ` +
            `A${radius},${radius} 0 0 0 ${vertex.x + radius * Math.cos(momentumAngle)},${vertex.y + radius * Math.sin(momentumAngle)}`,
        );
    }

    svg.append("circle").attr("cx", pv.x).attr("cy", pv.y).attr("r", 4.5).attr("fill", ink).attr("stroke", paper).attr("stroke-width", 2);
    const dots = [];
    starts.forEach((start, i) => {
      if (o.commonVertex && i > 0) return;
      dots.push(
        svg.append("circle").attr("class", "candidate-dot").attr("cx", start.x).attr("cy", start.y).attr("r", o.commonVertex ? 4.5 : 3.5).attr("fill", o.color).attr("stroke", paper).attr("stroke-width", 2).node(),
      );
    });

    const label = (x, y, text, anchor, quiet) =>
      svg.append("text").attr("class", quiet ? "label-quiet" : "label").attr("x", x).attr("y", y).attr("text-anchor", anchor || "start").text(text);
    // On narrow screens the labels are shorter, and the two orientation labels go.
    label(pv.x, pv.y + 26, compact ? "collision" : "proton collision", compact ? "start" : "middle");
    if (!compact) label(width * 0.8, 24, "tracking stations", "end", true);
    if (o.annotate) {
      const tauLike = o.pointsBack && o.commonVertex && o.isolated;
      if (!compact) {
        label((pv.x + vertex.x) / 2, (pv.y + vertex.y) / 2 + 22, tauLike ? "τ flies, unseen" : "line to the decay point", "middle", true);
      }
      label(vertex.x, vertex.y - 18, o.commonVertex ? (compact ? "one point" : "one common decay point") : "no common point", "middle");
      const tip = { x: vertex.x + arrow * Math.cos(momentumAngle), y: vertex.y + arrow * Math.sin(momentumAngle) };
      const pointing = o.pointsBack ? (compact ? "points back" : "momentum points back along the flight") : compact ? "points away" : "momentum points elsewhere";
      label(tip.x + 8, tip.y - 9, pointing);
      const edge = { x: vertex.x + coneLength * 0.92 * Math.cos(coneHigh), y: vertex.y + coneLength * 0.92 * Math.sin(coneHigh) };
      const isolation = o.isolated ? (compact ? "alone" : "isolation cone: nothing else inside") : compact ? "tracks nearby" : "isolation cone: other tracks inside";
      label(edge.x, edge.y + 18, isolation, "middle", true);
    }

    if (o.animate) animate([...candidatePaths, ...nearPaths, ...otherPaths]);

    // The caller can recolour the candidate, for example after a guess.
    return {
      recolour(color) {
        candidatePaths.forEach((path) => path.setAttribute("stroke", color));
        dots.forEach((dot) => dot.setAttribute("fill", color));
      },
    };
  }

  return { draw };
})();
