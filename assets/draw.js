/* Play tab: draw the next 12 months on the game chart, then animate the reveal.
   Pattern from the NYT "You Draw It": pointer position -> data units with Plotly's
   axis converters, snapped to whole months. The drawing lives on the graph div
   (gd._draw) and is mirrored into the user-path store for the server.
   The header horse, the counting numbers and the race replay are here too. */
(function () {
  const N = 12;
  const plotOf = (el) => {
    const g = el && el.closest && el.closest("#game-fig");
    return g && g.querySelector(".js-plotly-plot");
  };

  // Linear interpolation from today's value (month 0) through every drawn month,
  // up to the last drawn month. Months after it stay undrawn.
  function fill(vals, anchor) {
    const pts = [[0, anchor]];
    vals.forEach((v, i) => { if (v != null) pts.push([i + 1, v]); });
    const out = [];
    for (let m = 1; m <= pts[pts.length - 1][0]; m++) {
      let k = 1;
      while (pts[k][0] < m) k++;
      const [x0, y0] = pts[k - 1], [x1, y1] = pts[k];
      out.push(y0 + ((y1 - y0) * (m - x0)) / (x1 - x0));
    }
    return out;
  }

  // Drawing state for the round on screen; reset when the server sends a new round.
  function state(gd) {
    const key = gd.layout && gd.layout.meta;
    if (!key || !String(key).startsWith("draw")) return null;
    if (!gd._draw || gd._draw.key !== key) {
      const h = gd.data.find((t) => t.name === "History");
      gd._draw = { key, vals: Array(N).fill(null), anchor: h.y[h.y.length - 1] };
    }
    if (!gd._drawHooked) {
      // A server redraw of the same round (e.g. after a hint) can carry an older copy
      // of the drawing; put the current one back.
      gd._drawHooked = true;
      gd.on("plotly_afterplot", () => {
        const d = gd._draw, i = gd.data.findIndex((t) => t.name === "You");
        if (!d || gd.layout.meta !== d.key || i < 0) return;
        if (gd.data[i].x.length !== fill(d.vals, d.anchor).length + 1) render(gd, true);
      });
    }
    return gd._draw;
  }

  function render(gd, quiet) {
    const d = gd._draw, shown = fill(d.vals, d.anchor);
    const i = gd.data.findIndex((t) => t.name === "You");
    Plotly.restyle(gd, { x: [[0, ...shown.map((_, k) => k + 1)]], y: [[d.anchor, ...shown]] }, [i]);
    if (quiet) return;
    const path = d.vals[N - 1] != null ? shown : null;
    window.dash_clientside.set_props("user-path", { data: { shown, path } });
  }

  // Pointer -> (month 1..12, value clamped to the y-axis range).
  function toData(gd, e) {
    const xa = gd._fullLayout.xaxis, ya = gd._fullLayout.yaxis;
    const r = gd.getBoundingClientRect();
    const x = xa.p2l(e.clientX - r.left - xa._offset);
    const y = ya.p2l(e.clientY - r.top - ya._offset);
    const [lo, hi] = ya.range;
    return [x, Math.min(N, Math.max(1, Math.round(x))), Math.min(hi, Math.max(lo, y))];
  }

  let active = null, last = null;
  function move(e) {
    const [, m, y] = toData(active, e), d = active._draw;
    // A fast drag skips months; fill them along the stroke.
    if (last && last[0] !== m) {
      const [m0, y0] = last, s = m > m0 ? 1 : -1;
      for (let k = m0 + s; k !== m; k += s) d.vals[k - 1] = y0 + ((y - y0) * (k - m0)) / (m - m0);
    }
    d.vals[m - 1] = y;
    last = [m, y];
    render(active);
  }
  document.addEventListener("pointerdown", (e) => {
    const gd = plotOf(e.target);
    if (!gd || !state(gd)) return;
    active = gd; // a stroke may start anywhere on the chart; it snaps to month 1
    last = null;
    e.preventDefault();
    move(e);
  }, true);
  document.addEventListener("pointermove", (e) => { if (active) move(e); }, true);
  // pointercancel too: if the browser ever takes the touch over, end the stroke instead of leaving it live.
  const end = () => {
    if (!active) return;
    // Let go early and the line stays flat at the last drawn value up to month 12.
    const d = active._draw;
    const lastDrawn = d.vals.reduce((k, v, i) => (v != null ? i : k), -1);
    if (lastDrawn >= 0 && lastDrawn < N - 1) {
      d.vals.fill(d.vals[lastDrawn], lastDrawn + 1);
      render(active);
    }
    active = null;
  };
  document.addEventListener("pointerup", end, true);
  document.addEventListener("pointercancel", end, true);

  // A few dozen emojis at random places and speeds; style.css animates them.
  const rnd = (a, b) => a + Math.random() * (b - a);
  function emojis(box, set, n, vars) {
    box.replaceChildren(...Array.from({ length: n }, (_, i) => {
      const s = document.createElement("span");
      s.textContent = set[i % set.length];
      for (const [k, v] of Object.entries(vars())) s.style.setProperty(k, v);
      return s;
    }));
  }
  // Great round (GREAT_ROUND in game.py): emojis fly out from the middle of the chart, then remove themselves.
  function burst(el) {
    const r = el.getBoundingClientRect(), box = document.createElement("div");
    box.className = "burst";
    box.style.left = r.left + r.width / 2 + "px";
    box.style.top = r.top + r.height / 2 + "px";
    emojis(box, ["🎉", "⭐", "🎊"], 24, () => {
      const a = rnd(0, 2 * Math.PI), d = rnd(90, 260);
      return { "--dx": Math.cos(a) * d + "px", "--dy": Math.sin(a) * d + "px", "--turn": rnd(-360, 360) + "deg" };
    });
    document.body.append(box);
    setTimeout(() => box.remove(), 1500);
  }
  // Both pop-up buttons, and a click outside the card, close it. Esc is native.
  document.addEventListener("click", (e) => {
    const pop = e.target.closest && e.target.closest("#end-pop");
    if (pop && (e.target === pop || e.target.closest("button"))) pop.close();
  });
  let finished = null; // the last game whose pop-up was shown

  const still = window.matchMedia("(prefers-reduced-motion: reduce)");

  // Count the number at the start of `text` from `from` to its value in 0.6s. The sign, the
  // decimals and the unit stay, and the last frame is always the exact text.
  function count(el, text, from, delay = 0) {
    cancelAnimationFrame(el._count);
    const [, sign, num, unit] = text.match(/^([+-]?)(\d+\.?\d*)(.*)$/) || [];
    el._value = Number(num);
    if (!num || still.matches) { el.textContent = text; return; }
    const to = el._value, places = (num.split(".")[1] || "").length;
    const start = performance.now() + delay;
    const step = (now) => {
      const t = Math.min(1, Math.max(0, (now - start) / 600)), ease = 1 - (1 - t) ** 3;
      el._value = from + (to - from) * ease;
      el.textContent = t < 1 ? sign + el._value.toFixed(places) + unit : text;
      if (t < 1) el._count = requestAnimationFrame(step);
    };
    step(start);
  }

  // One stride at a time, so the horse always lands before it stops.
  let galloping = false;
  function gallop(strides) {
    const horse = document.querySelector("header .team-mark");
    galloping = strides > 0 || !!document.querySelector("#kpis[data-dash-is-loading]");
    if (!galloping || still.matches) { galloping = false; return; }
    horse.animate([
      { transform: "none" },
      { transform: "translate(2px, -5px) rotate(-9deg)", offset: 0.3 },
      { transform: "translate(4px, -3px) rotate(2deg)", offset: 0.6 },
      { transform: "translate(1px, 0) rotate(6deg)", offset: 0.8 },
      { transform: "none" },
    ], { duration: 450, easing: "ease-in-out" }).onfinish = () => gallop(strides - 1);
  }
  let shown = null; // the window and horizon on screen

  // Run something once the element is on the screen: on phones most charts are further down.
  const waiting = new WeakMap();
  const inView = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    inView.unobserve(e.target);
    waiting.get(e.target)();
  }), { threshold: 0.3 });
  function whenSeen(el, run) {
    waiting.set(el, run);
    inView.unobserve(el);
    inView.observe(el);
  }
  function replay(chart) {
    // Not the tab fade, or a held chart would stay invisible.
    const moves = () => chart.getAnimations({ subtree: true }).filter((a) => a.animationName !== "rise");
    moves().forEach((a) => { a.pause(); a.currentTime = 0; });
    whenSeen(chart, () => moves().forEach((a) => a.play()));
  }
  document.addEventListener("animationstart", (e) => {
    if (e.animationName === "sweep") replay(e.target.closest(".dash-graph"));
  });

  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    game: {
      // The controls changed (or the page opened): the horse runs until the results are in.
      start: function () {
        if (!galloping) gallop(shown ? 1 : 4);
      },
      // New results: count the cards from the numbers on screen and run the race again.
      results: function (cards, n_eval, h) {
        document.querySelectorAll("#kpis .kpi-value").forEach((el, i) => {
          // the text from the server, because the one on screen may still be counting
          count(el, cards[i].props.children[1].props.children, el._value || 0, shown ? 0 : i * 70);
        });
        const now = n_eval + "/" + h;
        if (now === shown) return;
        // At first the Data tab is open and its chart was empty until now.
        const charts = shown ? ".race" : "#data-fig, .race";
        shown = now;
        document.querySelectorAll(charts).forEach(replay);
      },
      // Keyboard fallback: a straight line from today's value to the typed month-12 value.
      straight: function () {
        // Read the box directly: Dash commits a number input's value on blur, after the click.
        const v = document.getElementById("fallback-y").value;
        const gd = document.querySelector("#game-fig .js-plotly-plot");
        const d = gd && state(gd);
        if (d && v != null && v !== "") {
          d.vals = Array.from({ length: N }, (_, k) => d.anchor + ((Number(v) - d.anchor) * (k + 1)) / N);
          render(gd);
        }
        return window.dash_clientside.no_update;
      },
      // One tick per month: extend the actual path, then show the models and the score card.
      reveal: function (n, data) {
        const chart = () => document.querySelector("#game-fig .js-plotly-plot");
        const gd = chart(), hidden = { display: "none" };
        if (!data) return hidden;
        if (!gd) {
          // Another tab is open: stop, and start again when the chart is back.
          const tick = (props) => window.dash_clientside.set_props("reveal-tick", props);
          tick({ disabled: true });
          const wait = setInterval(() => {
            if (!chart()) return;
            clearInterval(wait);
            tick({ n_intervals: 0, disabled: false });
          }, 200);
          return hidden;
        }
        const i = gd.data.findIndex((t) => t.name === "Actual");
        if (i < 0) return hidden;
        const k = Math.min(n || 0, data.x.length - 1);
        Plotly.restyle(gd, { x: [data.x.slice(0, k + 1)], y: [data.y.slice(0, k + 1)] }, [i]);
        if (k < data.x.length - 1) return hidden;
        const models = gd.data.map((t, j) => (t.meta === "model" ? j : -1)).filter((j) => j >= 0);
        Plotly.restyle(gd, { visible: true }, models);
        const points = document.querySelector("#score-card .breakdown");
        whenSeen(points, () => points.querySelectorAll("span:last-child").forEach((el) => count(el, el.textContent, 0)));
        if (data.great) burst(gd);
        return {};
      },
      // Open the pop-up once per finished game: not on a reload or when the tab is reopened.
      finish: function (_body, stamp) {
        const pop = document.getElementById("end-pop");
        if (pop && stamp && stamp !== finished) {
          finished = stamp;
          const set = Array.from(pop.querySelector(".pop-emoji").textContent);
          emojis(pop.querySelector(".rain"), set, 36, () => ({
            left: rnd(0, 96) + "%", "font-size": rnd(20, 40) + "px",
            "animation-duration": rnd(2.5, 5) + "s", "animation-delay": rnd(0, 2) + "s",
          }));
          pop.showModal();
          const score = pop.querySelector(".pop-score");
          count(score, score.textContent, 0);
        }
        return window.dash_clientside.no_update;
      },
    },
  });
})();
