/* Play tab: draw the next 12 months on the game chart, then animate the reveal.
   Pattern from the NYT "You Draw It": pointer position -> data units with Plotly's
   axis converters, snapped to whole months. The drawing lives on the graph div
   (gd._draw) and is mirrored into the user-path store for the server. */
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

  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    game: {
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
        const gd = document.querySelector("#game-fig .js-plotly-plot");
        const hidden = { display: "none" };
        if (!gd || !data) return hidden;
        const i = gd.data.findIndex((t) => t.name === "Actual");
        if (i < 0) return hidden;
        const k = Math.min(n || 0, data.x.length - 1);
        Plotly.restyle(gd, { x: [data.x.slice(0, k + 1)], y: [data.y.slice(0, k + 1)] }, [i]);
        if (k < data.x.length - 1) return hidden;
        const models = gd.data.map((t, j) => (t.meta === "model" ? j : -1)).filter((j) => j >= 0);
        Plotly.restyle(gd, { visible: true }, models);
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
        }
        return window.dash_clientside.no_update;
      },
    },
  });
})();
