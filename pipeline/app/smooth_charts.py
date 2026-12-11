"""Komponen visual halus (tanpa CDN eksternal) untuk Dashboard Subway NYC:
1. Hybrid Cluster Card: gabungan Mini Sparkline SVG + 24-hour Equalizer bars dengan animasi hover.
2. Interactive Smooth Spline Chart: kurva SVG animasi draw-in, crosshair & halo dot mengikuti kursor,
   tooltip melayang adaptif, zona arsiran, garis ambang, dan klik-legend.
"""
from __future__ import annotations

import html
import json
from typing import Any


def cluster_hybrid_card_html(
    *,
    name: str,
    desc: str,
    station_count: int,
    avg_compact: str,
    color: str,
    tint: str,
    curve_24h: list[float],
) -> str:
    """Kartu gabungan Opsi 1 (Mini Sparkline) + Opsi 4 (24h Equalizer) yang sejajar & interaktif."""
    vals = [max(0.0, float(v)) for v in (curve_24h if len(curve_24h) == 24 else [1.0] * 24)]
    max_v = max(vals) or 1.0

    # 24 batang equalizer di lapisan belakang (staggered hover animation)
    eq_bars = []
    for i, v in enumerate(vals):
        h_pct = max(10, round((v / max_v) * 86))
        delay_ms = i * 10
        eq_bars.append(
            f'<span class="hyb-eq-bar" style="height:{h_pct}%;background:{color};'
            f'transition-delay:{delay_ms}ms;"></span>'
        )

    # Kurva smooth Bezier sparkline melapisi equalizer
    w, h = 240.0, 56.0
    pts = [(i / 23.0 * w, h - 5.0 - (v / max_v) * (h - 12.0)) for i, v in enumerate(vals)]
    d_parts = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        cx = (x0 + x1) / 2.0
        d_parts.append(f"C {cx:.1f} {y0:.1f}, {cx:.1f} {y1:.1f}, {x1:.1f} {y1:.1f}")
    d_str = " ".join(d_parts)
    area_str = f"{d_str} L {w:.1f} {h:.1f} L 0 {h:.1f} Z"
    gid = "hybg" + color.replace("#", "")

    name_esc = html.escape(name)
    desc_esc = html.escape(desc)
    avg_esc = html.escape(avg_compact)

    return (
        f'<div class="hyb-card" style="--accent:{color};--tint:{tint};">'
        f'  <div class="hyb-top">'
        f'    <div>'
        f'      <div class="hyb-head"><span class="hyb-dot" style="background:{color};"></span>'
        f'        <span class="hyb-name">{name_esc}</span></div>'
        f'      <div class="hyb-metric">{avg_esc}<span class="hyb-unit"> /hari</span></div>'
        f'    </div>'
        f'    <span class="hyb-badge" style="background:{tint};color:{color};">{station_count} stasiun</span>'
        f'  </div>'
        f'  <div class="hyb-viz">'
        f'    <div class="hyb-eq">{"".join(eq_bars)}</div>'
        f'    <svg viewBox="0 0 {w:.0f} {h:.0f}" preserveAspectRatio="none" class="hyb-spark">'
        f'      <defs>'
        f'        <linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
        f'          <stop offset="0%" stop-color="{color}" stop-opacity="0.18"/>'
        f'          <stop offset="100%" stop-color="{color}" stop-opacity="0.0"/>'
        f'        </linearGradient>'
        f'      </defs>'
        f'      <path d="{area_str}" fill="url(#{gid})"/>'
        f'      <path class="hyb-line" d="{d_str}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round"/>'
        f'    </svg>'
        f'  </div>'
        f'  <div class="hyb-foot">'
        f'    <div class="hyb-desc">{desc_esc}</div>'
        f'    <div class="hyb-axis"><span>00.00</span><span>12.00</span><span>23.00</span></div>'
        f'  </div>'
        f'</div>'
    )


def smooth_spline_html(
    *,
    title: str,
    x_labels: list[str],
    series: list[dict[str, Any]],
    height: int = 340,
    y_suffix: str = "",
    y_decimals: int = 0,
    y_min_zero: bool = True,
    value_suffix: str = "",
    vzones: list[dict[str, Any]] | None = None,
    hline: dict[str, Any] | None = None,
    danger_above: dict[str, Any] | None = None,
    pin_index: int | None = None,
    pin_series_idx: int = 0,
    x_tick_step: int = 3,
    extra_hover_rows: list[str] | None = None,
) -> str:
    """Bangun HTML/SVG grafik spline interaktif super halus (draw-in + gliding hover + klik legend)."""
    payload = {
        "title": title,
        "xLabels": x_labels,
        "series": series,
        "ySuffix": y_suffix,
        "yDecimals": y_decimals,
        "yMinZero": y_min_zero,
        "valueSuffix": value_suffix,
        "vzones": vzones or [],
        "hline": hline,
        "dangerAbove": danger_above,
        "pinIndex": pin_index,
        "pinSeriesIdx": pin_series_idx,
        "xTickStep": max(1, int(x_tick_step)),
        "extraHoverRows": extra_hover_rows or [],
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    card_h = max(180, int(height) - 14)

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; background: transparent;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #0F172A; overflow: hidden;
  }}
  .wrap {{
    padding: 4px 2px 10px 2px;
  }}
  .card {{
    position: relative;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 14px 16px 10px 16px;
    height: {card_h}px;
    display: flex;
    flex-direction: column;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                border-color 0.24s ease;
  }}
  .card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 12px 26px -12px rgba(15, 23, 42, 0.14);
    border-color: #CBD5E1;
  }}
  .head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 6px;
    flex-shrink: 0;
  }}
  .title {{
    font-size: 14px;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.01em;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid #E2E8F0;
    background: #F8FAFC;
    font-size: 11.5px;
    font-weight: 500;
    color: #334155;
    cursor: pointer;
    user-select: none;
    transition: opacity 0.18s ease, border-color 0.18s ease, background 0.18s ease;
  }}
  .leg-item:hover {{
    border-color: #94A3B8;
    background: #FFFFFF;
  }}
  .leg-item.muted {{
    opacity: 0.38;
  }}
  .leg-dot {{
    width: 8px;
    height: 8px;
    border-radius: 999px;
    flex-shrink: 0;
  }}
  .stage {{
    position: relative;
    flex: 1;
    min-height: 0;
    width: 100%;
  }}
  svg {{
    display: block;
    width: 100%;
    height: 100%;
    overflow: visible;
  }}
  .spline-path {{
    transition: opacity 0.25s ease;
  }}
  .spline-area {{
    opacity: 0;
    animation: fadeArea 0.65s ease 0.22s forwards;
    transition: opacity 0.25s ease;
  }}
  @keyframes fadeArea {{
    to {{ opacity: 1; }}
  }}
  .hover-guide {{
    transition: transform 0.08s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.15s ease;
  }}
  .hover-dot-grp {{
    transition: transform 0.08s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.15s ease;
  }}
  .tooltip {{
    position: absolute;
    top: 8px;
    left: 0;
    pointer-events: none;
    background: rgba(255, 255, 255, 0.96);
    backdrop-filter: blur(8px);
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 8px 11px;
    min-width: 145px;
    box-shadow: 0 12px 28px -8px rgba(15, 23, 42, 0.16);
    font-size: 12px;
    opacity: 0;
    transform: translate3d(0, 4px, 0);
    transition: opacity 0.14s ease, transform 0.09s cubic-bezier(0.22, 1, 0.36, 1);
    z-index: 10;
  }}
  .tooltip.show {{
    opacity: 1;
  }}
  .tt-x {{
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 5px;
    font-size: 12px;
  }}
  .tt-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 2px 0;
    color: #475569;
  }}
  .tt-left {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .tt-val {{
    font-weight: 700;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
  }}
  .tt-extra {{
    margin-top: 4px;
    padding-top: 4px;
    border-top: 1px solid #F1F5F9;
    font-size: 11px;
    color: #64748B;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="head">
      <div class="title" id="chartTitle"></div>
      <div class="legend" id="legend"></div>
    </div>
    <div class="stage" id="stage">
      <svg id="svg"></svg>
      <div class="tooltip" id="tooltip"></div>
    </div>
  </div>
</div>

<script>
const CFG = {data_json};
document.getElementById("chartTitle").textContent = CFG.title || "";

const visible = CFG.series.map(() => true);
const legendEl = document.getElementById("legend");
if (CFG.series.length > 1) {{
  CFG.series.forEach((s, idx) => {{
    const btn = document.createElement("div");
    btn.className = "leg-item";
    btn.innerHTML = `<span class="leg-dot" style="background:${{s.color}}"></span><span>${{s.name}}</span>`;
    btn.addEventListener("click", () => {{
      const activeCount = visible.filter(Boolean).length;
      if (visible[idx] && activeCount === 1) return;
      visible[idx] = !visible[idx];
      btn.classList.toggle("muted", !visible[idx]);
      draw(false);
    }});
    legendEl.appendChild(btn);
  }});
}}

function fmtNum(v, dec) {{
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const fixed = Number(v).toFixed(dec);
  const parts = fixed.split(".");
  parts[0] = parts[0].replace(/\\B(?=(\\d{{3}})+(?!\\d))/g, ".");
  return parts.length > 1 ? parts[0] + "," + parts[1] : parts[0];
}}

function fmtAxisY(v) {{
  if (CFG.ySuffix === "%") return fmtNum(v, CFG.yDecimals) + "%";
  const av = Math.abs(v);
  if (av >= 1000000) return (v / 1000000).toFixed(1).replace(/\\.0$/, "").replace(".", ",") + " jt";
  if (av >= 10000) return Math.round(v / 1000) + " rb";
  if (av >= 1000) return (v / 1000).toFixed(1).replace(/\\.0$/, "").replace(".", ",") + " rb";
  return fmtNum(v, CFG.yDecimals) + (CFG.ySuffix || "");
}}

function catmullRomPath(pts) {{
  if (pts.length === 0) return "";
  if (pts.length === 1) return `M ${{pts[0][0]}} ${{pts[0][1]}}`;
  let d = `M ${{pts[0][0].toFixed(1)}} ${{pts[0][1].toFixed(1)}}`;
  for (let i = 0; i < pts.length - 1; i++) {{
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(pts.length - 1, i + 2)];
    const cp1x = p1[0] + (p2[0] - p0[0]) / 6;
    const cp1y = p1[1] + (p2[1] - p0[1]) / 6;
    const cp2x = p2[0] - (p3[0] - p1[0]) / 6;
    const cp2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C ${{cp1x.toFixed(1)}} ${{cp1y.toFixed(1)}}, ${{cp2x.toFixed(1)}} ${{cp2y.toFixed(1)}}, ${{p2[0].toFixed(1)}} ${{p2[1].toFixed(1)}}`;
  }}
  return d;
}}

const stage = document.getElementById("stage");
const svg = document.getElementById("svg");
const tooltip = document.getElementById("tooltip");

let hasAnimated = false;

function draw(animate) {{
  const W = Math.max(240, stage.clientWidth);
  const H = Math.max(120, stage.clientHeight);
  const pad = {{ l: 48, r: 16, t: 14, b: 26 }};
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const n = CFG.xLabels.length;
  if (n === 0) return;

  let allVals = [];
  CFG.series.forEach((s, i) => {{
    if (!visible[i]) return;
    s.values.forEach(v => {{ if (v !== null && v !== undefined && !Number.isNaN(v)) allVals.push(v); }});
  }});
  if (CFG.hline && CFG.hline.y !== undefined) allVals.push(CFG.hline.y);
  if (allVals.length === 0) allVals = [0, 1];

  let yMin = CFG.yMinZero ? Math.min(0, ...allVals) : Math.min(...allVals);
  let yMax = Math.max(...allVals);
  if (yMax === yMin) {{ yMax = yMin + 1; }}
  const ySpan = yMax - yMin;
  yMax = yMax + ySpan * 0.14;
  if (!CFG.yMinZero) yMin = yMin - ySpan * 0.1;

  const xPos = (i) => pad.l + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yPos = (v) => pad.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const ns = "http://www.w3.org/2000/svg";
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);

  const defs = document.createElementNS(ns, "defs");
  CFG.series.forEach((s, i) => {{
    const g = document.createElementNS(ns, "linearGradient");
    g.setAttribute("id", `grad_${{i}}`);
    g.setAttribute("x1", "0"); g.setAttribute("y1", "0");
    g.setAttribute("x2", "0"); g.setAttribute("y2", "1");
    const s1 = document.createElementNS(ns, "stop");
    s1.setAttribute("offset", "0%");
    s1.setAttribute("stop-color", s.color);
    s1.setAttribute("stop-opacity", s.fillOpacity !== undefined ? String(s.fillOpacity) : "0.14");
    const s2 = document.createElementNS(ns, "stop");
    s2.setAttribute("offset", "100%");
    s2.setAttribute("stop-color", s.color);
    s2.setAttribute("stop-opacity", "0.0");
    g.appendChild(s1); g.appendChild(s2);
    defs.appendChild(g);
  }});
  svg.appendChild(defs);

  // Shaded danger zone above threshold
  if (CFG.dangerAbove && CFG.dangerAbove.y !== undefined) {{
    const yThr = Math.max(pad.t, Math.min(pad.t + plotH, yPos(CFG.dangerAbove.y)));
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", pad.l);
    rect.setAttribute("y", pad.t);
    rect.setAttribute("width", plotW);
    rect.setAttribute("height", Math.max(0, yThr - pad.t));
    rect.setAttribute("fill", CFG.dangerAbove.color || "rgba(225, 29, 72, 0.055)");
    svg.appendChild(rect);
    if (CFG.dangerAbove.label) {{
      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", pad.l + plotW - 6);
      lbl.setAttribute("y", pad.t + 13);
      lbl.setAttribute("text-anchor", "end");
      lbl.setAttribute("font-size", "10.5");
      lbl.setAttribute("font-weight", "600");
      lbl.setAttribute("fill", "#E11D48");
      lbl.textContent = CFG.dangerAbove.label;
      svg.appendChild(lbl);
    }}
  }}

  // Vertical shaded rush zones
  CFG.vzones.forEach(z => {{
    const x0 = xPos(Math.max(0, Math.min(n - 1, z.start)));
    const x1 = xPos(Math.max(0, Math.min(n - 1, z.end)));
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", Math.min(x0, x1));
    rect.setAttribute("y", pad.t);
    rect.setAttribute("width", Math.abs(x1 - x0));
    rect.setAttribute("height", plotH);
    rect.setAttribute("rx", "4");
    rect.setAttribute("fill", z.color || "rgba(15, 23, 42, 0.04)");
    svg.appendChild(rect);
    if (z.label) {{
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", Math.min(x0, x1) + 6);
      t.setAttribute("y", pad.t + 13);
      t.setAttribute("font-size", "10.5");
      t.setAttribute("font-weight", "600");
      t.setAttribute("fill", z.textColor || "#64748B");
      t.textContent = z.label;
      svg.appendChild(t);
    }}
  }});

  // Y gridlines & labels
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {{
    const val = yMin + (i / yTicks) * (yMax - yMin);
    const yy = yPos(val);
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", pad.l); line.setAttribute("x2", pad.l + plotW);
    line.setAttribute("y1", yy); line.setAttribute("y2", yy);
    line.setAttribute("stroke", "rgba(15, 23, 42, 0.07)");
    line.setAttribute("stroke-width", "1");
    svg.appendChild(line);

    const txt = document.createElementNS(ns, "text");
    txt.setAttribute("x", pad.l - 8);
    txt.setAttribute("y", yy + 3.5);
    txt.setAttribute("text-anchor", "end");
    txt.setAttribute("font-size", "10.5");
    txt.setAttribute("fill", "#64748B");
    txt.textContent = fmtAxisY(val);
    svg.appendChild(txt);
  }}

  // X labels
  const step = CFG.xTickStep;
  for (let i = 0; i < n; i++) {{
    if (i % step !== 0 && i !== n - 1) continue;
    if (i === n - 1 && (n - 1) % step !== 0 && n > 6 && (n - 1 - Math.floor((n - 1) / step) * step) < step * 0.5) continue;
    const xx = xPos(i);
    const txt = document.createElementNS(ns, "text");
    txt.setAttribute("x", xx);
    txt.setAttribute("y", pad.t + plotH + 17);
    txt.setAttribute("text-anchor", i === 0 ? "start" : (i === n - 1 ? "end" : "middle"));
    txt.setAttribute("font-size", "10.5");
    txt.setAttribute("fill", "#64748B");
    txt.textContent = CFG.xLabels[i];
    svg.appendChild(txt);
  }}

  // Horizontal threshold line
  if (CFG.hline && CFG.hline.y !== undefined) {{
    const yy = yPos(CFG.hline.y);
    const hl = document.createElementNS(ns, "line");
    hl.setAttribute("x1", pad.l); hl.setAttribute("x2", pad.l + plotW);
    hl.setAttribute("y1", yy); hl.setAttribute("y2", yy);
    hl.setAttribute("stroke", CFG.hline.color || "#D97706");
    hl.setAttribute("stroke-width", "1.6");
    hl.setAttribute("stroke-dasharray", "5 4");
    svg.appendChild(hl);
    if (CFG.hline.label) {{
      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", pad.l + plotW - 4);
      lbl.setAttribute("y", yy - 5);
      lbl.setAttribute("text-anchor", "end");
      lbl.setAttribute("font-size", "10.5");
      lbl.setAttribute("font-weight", "600");
      lbl.setAttribute("fill", CFG.hline.color || "#D97706");
      lbl.textContent = CFG.hline.label;
      svg.appendChild(lbl);
    }}
  }}

  // Series areas & smooth splines
  const seriesPts = [];
  CFG.series.forEach((s, idx) => {{
    const pts = [];
    s.values.forEach((v, i) => {{
      if (v !== null && v !== undefined && !Number.isNaN(v)) {{
        pts.push([xPos(i), yPos(v), i, v]);
      }}
    }});
    seriesPts.push(pts);
    if (!visible[idx] || pts.length === 0) return;

    const d = catmullRomPath(pts);
    if (s.fill !== false) {{
      const baseY = yPos(Math.max(yMin, 0));
      const areaD = `${{d}} L ${{pts[pts.length - 1][0].toFixed(1)}} ${{baseY.toFixed(1)}} L ${{pts[0][0].toFixed(1)}} ${{baseY.toFixed(1)}} Z`;
      const area = document.createElementNS(ns, "path");
      area.setAttribute("d", areaD);
      area.setAttribute("fill", `url(#grad_${{idx}})`);
      area.setAttribute("class", "spline-area");
      svg.appendChild(area);
    }}

    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", s.color);
    path.setAttribute("stroke-width", s.width || "2.8");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    if (s.dashed) path.setAttribute("stroke-dasharray", "4 4");
    path.setAttribute("class", "spline-path");
    svg.appendChild(path);

    if (animate && !s.dashed) {{
      const len = path.getTotalLength();
      path.style.strokeDasharray = `${{len}}`;
      path.style.strokeDashoffset = `${{len}}`;
      requestAnimationFrame(() => {{
        path.style.transition = "stroke-dashoffset 0.85s cubic-bezier(0.22, 1, 0.36, 1)";
        path.style.strokeDashoffset = "0";
      }});
    }}
  }});

  // Pinned highlight dot (e.g. selected hour in Prediction)
  if (CFG.pinIndex !== null && CFG.pinIndex !== undefined) {{
    const sIdx = CFG.pinSeriesIdx || 0;
    const pts = seriesPts[sIdx] || [];
    const hit = pts.find(p => p[2] === CFG.pinIndex);
    if (hit && visible[sIdx]) {{
      const halo = document.createElementNS(ns, "circle");
      halo.setAttribute("cx", hit[0]); halo.setAttribute("cy", hit[1]); halo.setAttribute("r", "11");
      halo.setAttribute("fill", "rgba(217, 119, 6, 0.22)");
      svg.appendChild(halo);
      const dot = document.createElementNS(ns, "circle");
      dot.setAttribute("cx", hit[0]); dot.setAttribute("cy", hit[1]); dot.setAttribute("r", "5.5");
      dot.setAttribute("fill", "#D97706");
      dot.setAttribute("stroke", "#FFFFFF"); dot.setAttribute("stroke-width", "2.2");
      svg.appendChild(dot);
    }}
  }}

  // Gliding hover guide + glowing halo dots
  const guide = document.createElementNS(ns, "line");
  guide.setAttribute("x1", "0"); guide.setAttribute("x2", "0");
  guide.setAttribute("y1", pad.t); guide.setAttribute("y2", pad.t + plotH);
  guide.setAttribute("stroke", "#94A3B8");
  guide.setAttribute("stroke-width", "1.2");
  guide.setAttribute("stroke-dasharray", "3 3");
  guide.setAttribute("opacity", "0");
  guide.setAttribute("class", "hover-guide");
  svg.appendChild(guide);

  const hoverDots = CFG.series.map(s => {{
    const g = document.createElementNS(ns, "g");
    g.setAttribute("opacity", "0");
    g.setAttribute("class", "hover-dot-grp");
    const outer = document.createElementNS(ns, "circle");
    outer.setAttribute("r", "9.5");
    outer.setAttribute("fill", s.color);
    outer.setAttribute("fill-opacity", "0.20");
    const inner = document.createElementNS(ns, "circle");
    inner.setAttribute("r", "4.5");
    inner.setAttribute("fill", s.color);
    inner.setAttribute("stroke", "#FFFFFF");
    inner.setAttribute("stroke-width", "2");
    g.appendChild(outer); g.appendChild(inner);
    svg.appendChild(g);
    return g;
  }});

  // Invisible interactive overlay
  const hitRect = document.createElementNS(ns, "rect");
  hitRect.setAttribute("x", pad.l); hitRect.setAttribute("y", pad.t);
  hitRect.setAttribute("width", plotW); hitRect.setAttribute("height", plotH);
  hitRect.setAttribute("fill", "transparent");
  hitRect.style.cursor = "crosshair";
  svg.appendChild(hitRect);

  function onMove(ev) {{
    const rect = svg.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const ratio = Math.max(0, Math.min(1, (mx - pad.l) / plotW));
    const idx = n === 1 ? 0 : Math.round(ratio * (n - 1));
    const gx = xPos(idx);

    guide.setAttribute("opacity", "1");
    guide.style.transform = `translateX(${{gx}}px)`;

    let rowsHtml = "";
    CFG.series.forEach((s, sIdx) => {{
      const v = s.values[idx];
      if (!visible[sIdx] || v === null || v === undefined || Number.isNaN(v)) {{
        hoverDots[sIdx].setAttribute("opacity", "0");
        return;
      }}
      const gy = yPos(v);
      hoverDots[sIdx].setAttribute("opacity", "1");
      hoverDots[sIdx].style.transform = `translate(${{gx}}px, ${{gy}}px)`;
      const suffix = CFG.valueSuffix || CFG.ySuffix || "";
      rowsHtml += `<div class="tt-row"><span class="tt-left"><span class="leg-dot" style="background:${{s.color}}"></span>${{s.name}}</span><span class="tt-val">${{fmtNum(v, CFG.yDecimals)}}${{suffix}}</span></div>`;
    }});

    const extra = CFG.extraHoverRows[idx] ? `<div class="tt-extra">${{CFG.extraHoverRows[idx]}}</div>` : "";
    tooltip.innerHTML = `<div class="tt-x">${{CFG.xLabels[idx]}}</div>${{rowsHtml}}${{extra}}`;
    tooltip.classList.add("show");

    const ttW = tooltip.offsetWidth || 160;
    const placeLeft = gx + 16 + ttW > W;
    const tx = placeLeft ? Math.max(6, gx - ttW - 14) : Math.min(W - ttW - 6, gx + 14);
    tooltip.style.transform = `translate3d(${{tx}}px, 6px, 0)`;
  }}

  function onLeave() {{
    guide.setAttribute("opacity", "0");
    hoverDots.forEach(g => g.setAttribute("opacity", "0"));
    tooltip.classList.remove("show");
  }}

  hitRect.addEventListener("mousemove", onMove);
  hitRect.addEventListener("mouseleave", onLeave);
}}

const ro = new ResizeObserver(() => {{
  draw(!hasAnimated);
  hasAnimated = true;
}});
ro.observe(stage);
</script>
</body>
</html>"""


def smooth_log_scatter_html(
    *,
    title: str,
    points: list[dict[str, Any]],
    subtitle: str = "",
    height: int = 415,
) -> str:
    """Scatter interaktif skala logaritmik di sumbu X agar titik menyebar rata dan mudah dibaca."""
    payload = {"title": title, "subtitle": subtitle, "points": points}
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    card_h = max(240, int(height) - 14)

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; background: transparent;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #0F172A; overflow: hidden;
  }}
  .wrap {{ padding: 4px 2px 10px 2px; }}
  .card {{
    position: relative;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 14px 16px 10px 16px;
    height: {card_h}px;
    display: flex;
    flex-direction: column;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                border-color 0.24s ease;
  }}
  .card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 12px 26px -12px rgba(15, 23, 42, 0.14);
    border-color: #CBD5E1;
  }}
  .head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 4px;
    flex-shrink: 0;
  }}
  .title {{ font-size: 14px; font-weight: 700; color: #0F172A; }}
  .sub {{ font-size: 11.5px; color: #64748B; margin-bottom: 6px; flex-shrink: 0; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .leg-item {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2.5px 8.5px; border-radius: 999px;
    border: 1px solid #E2E8F0; background: #F8FAFC;
    font-size: 11px; font-weight: 500; color: #334155;
    cursor: pointer; user-select: none;
    transition: opacity 0.18s ease, border-color 0.18s ease;
  }}
  .leg-item:hover {{ border-color: #94A3B8; background: #FFFFFF; }}
  .leg-item.muted {{ opacity: 0.35; }}
  .leg-dot {{ width: 7.5px; height: 7.5px; border-radius: 999px; }}
  .stage {{ position: relative; flex: 1; min-height: 0; width: 100%; }}
  svg {{ display: block; width: 100%; height: 100%; overflow: visible; }}
  .pt-dot {{
    cursor: pointer;
    transition: r 0.16s cubic-bezier(0.22, 1, 0.36, 1), fill-opacity 0.16s ease, stroke-width 0.16s ease;
  }}
  .pt-halo {{
    pointer-events: none;
    transition: opacity 0.16s ease, r 0.16s ease;
  }}
  .tooltip {{
    position: absolute; top: 8px; left: 0; pointer-events: none;
    background: rgba(255, 255, 255, 0.96);
    backdrop-filter: blur(8px);
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 8px 11px;
    min-width: 170px;
    box-shadow: 0 12px 28px -8px rgba(15, 23, 42, 0.16);
    font-size: 12px;
    opacity: 0;
    transition: opacity 0.14s ease, transform 0.09s cubic-bezier(0.22, 1, 0.36, 1);
    z-index: 10;
  }}
  .tooltip.show {{ opacity: 1; }}
  .tt-name {{ font-weight: 700; color: #0F172A; font-size: 12.5px; }}
  .tt-boro {{ font-size: 11px; color: #64748B; margin-bottom: 5px; }}
  .tt-row {{ display: flex; justify-content: space-between; gap: 12px; font-size: 11.5px; color: #475569; margin: 2px 0; }}
  .tt-val {{ font-weight: 700; color: #0F172A; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="head">
      <div class="title" id="scTitle"></div>
      <div class="legend" id="legend"></div>
    </div>
    <div class="sub" id="scSub"></div>
    <div class="stage" id="stage">
      <svg id="svg"></svg>
      <div class="tooltip" id="tooltip"></div>
    </div>
  </div>
</div>

<script>
const CFG = {data_json};
document.getElementById("scTitle").textContent = CFG.title || "";
const subEl = document.getElementById("scSub");
if (CFG.subtitle) subEl.textContent = CFG.subtitle; else subEl.style.display = "none";

const groups = [];
const groupMap = new Map();
CFG.points.forEach(p => {{
  if (!groupMap.has(p.group)) {{
    groupMap.set(p.group, p.color);
    groups.push({{ name: p.group, color: p.color, active: true }});
  }}
}});

const legendEl = document.getElementById("legend");
groups.forEach(g => {{
  const el = document.createElement("div");
  el.className = "leg-item";
  el.innerHTML = `<span class="leg-dot" style="background:${{g.color}}"></span><span>${{g.name}}</span>`;
  el.addEventListener("click", () => {{
    const activeCount = groups.filter(x => x.active).length;
    if (g.active && activeCount === 1) return;
    g.active = !g.active;
    el.classList.toggle("muted", !g.active);
    draw();
  }});
  legendEl.appendChild(el);
}});

function fmtInt(v) {{
  return Math.round(v).toString().replace(/\\B(?=(\\d{{3}})+(?!\\d))/g, ".");
}}
function fmtX(v) {{
  if (v >= 1000) return Math.round(v / 1000) + " rb";
  return String(Math.round(v));
}}
function median(arr) {{
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}}

const stage = document.getElementById("stage");
const svg = document.getElementById("svg");
const tooltip = document.getElementById("tooltip");

function draw() {{
  const W = Math.max(260, stage.clientWidth);
  const H = Math.max(180, stage.clientHeight);
  const pad = {{ l: 46, r: 18, t: 16, b: 36 }};
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const activeSet = new Set(groups.filter(g => g.active).map(g => g.name));
  const pts = CFG.points.filter(p => activeSet.has(p.group) && p.x > 0);
  if (pts.length === 0) return;

  const xs = pts.map(p => p.x);
  const ys = pts.map(p => p.y);
  const logMin = Math.log10(Math.max(500, Math.min(...xs) * 0.72));
  const logMax = Math.log10(Math.max(...xs) * 1.35);
  let yMin = Math.min(0, ...ys);
  let yMax = Math.max(...ys);
  const yPad = Math.max(0.25, (yMax - yMin) * 0.16);
  yMax = yMax + yPad;
  if (yMin < 0) yMin -= yPad * 0.5;

  const xPos = (v) => pad.l + ((Math.log10(Math.max(1, v)) - logMin) / (logMax - logMin)) * plotW;
  const yPos = (v) => pad.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const medX = median(xs);
  const medY = median(ys);
  const mx = xPos(medX);
  const my = yPos(medY);

  const ns = "http://www.w3.org/2000/svg";
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);

  // Subtle quadrant tints (right side: busy stations)
  const qTopRight = document.createElementNS(ns, "rect");
  qTopRight.setAttribute("x", mx); qTopRight.setAttribute("y", pad.t);
  qTopRight.setAttribute("width", Math.max(0, pad.l + plotW - mx));
  qTopRight.setAttribute("height", Math.max(0, my - pad.t));
  qTopRight.setAttribute("fill", "rgba(225, 29, 72, 0.035)");
  svg.appendChild(qTopRight);

  const qBotRight = document.createElementNS(ns, "rect");
  qBotRight.setAttribute("x", mx); qBotRight.setAttribute("y", my);
  qBotRight.setAttribute("width", Math.max(0, pad.l + plotW - mx));
  qBotRight.setAttribute("height", Math.max(0, pad.t + plotH - my));
  qBotRight.setAttribute("fill", "rgba(13, 148, 136, 0.035)");
  svg.appendChild(qBotRight);

  // Y gridlines
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {{
    const val = yMin + (i / yTicks) * (yMax - yMin);
    const yy = yPos(val);
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", pad.l); line.setAttribute("x2", pad.l + plotW);
    line.setAttribute("y1", yy); line.setAttribute("y2", yy);
    line.setAttribute("stroke", "rgba(15, 23, 42, 0.06)");
    svg.appendChild(line);

    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", pad.l - 8); t.setAttribute("y", yy + 3.5);
    t.setAttribute("text-anchor", "end"); t.setAttribute("font-size", "10.5");
    t.setAttribute("fill", "#64748B");
    t.textContent = val.toFixed(1).replace(".", ",") + " mnt";
    svg.appendChild(t);
  }}

  // Log X ticks
  const candTicks = [1000, 2000, 5000, 10000, 25000, 50000, 100000, 150000];
  let lastTx = -999;
  candTicks.forEach(v => {{
    const xx = xPos(v);
    if (xx < pad.l + 4 || xx > pad.l + plotW - 4 || xx - lastTx < 46) return;
    lastTx = xx;
    const gl = document.createElementNS(ns, "line");
    gl.setAttribute("x1", xx); gl.setAttribute("x2", xx);
    gl.setAttribute("y1", pad.t); gl.setAttribute("y2", pad.t + plotH);
    gl.setAttribute("stroke", "rgba(15, 23, 42, 0.04)");
    svg.appendChild(gl);

    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", xx); t.setAttribute("y", pad.t + plotH + 16);
    t.setAttribute("text-anchor", "middle"); t.setAttribute("font-size", "10.5");
    t.setAttribute("fill", "#64748B");
    t.textContent = fmtX(v);
    svg.appendChild(t);
  }});

  // Axis caption
  const xCap = document.createElementNS(ns, "text");
  xCap.setAttribute("x", pad.l + plotW / 2); xCap.setAttribute("y", H - 3);
  xCap.setAttribute("text-anchor", "middle"); xCap.setAttribute("font-size", "10.5");
  xCap.setAttribute("fill", "#94A3B8");
  xCap.textContent = "Rata-rata penumpang/hari (skala log)";
  svg.appendChild(xCap);

  // Median crosshairs
  const vMed = document.createElementNS(ns, "line");
  vMed.setAttribute("x1", mx); vMed.setAttribute("x2", mx);
  vMed.setAttribute("y1", pad.t); vMed.setAttribute("y2", pad.t + plotH);
  vMed.setAttribute("stroke", "#CBD5E1"); vMed.setAttribute("stroke-dasharray", "4 4");
  svg.appendChild(vMed);

  const hMed = document.createElementNS(ns, "line");
  hMed.setAttribute("x1", pad.l); hMed.setAttribute("x2", pad.l + plotW);
  hMed.setAttribute("y1", my); hMed.setAttribute("y2", my);
  hMed.setAttribute("stroke", "#CBD5E1"); hMed.setAttribute("stroke-dasharray", "4 4");
  svg.appendChild(hMed);

  // Quadrant labels (4 corners, super readable)
  const qLabels = [
    {{ x: pad.l + plotW - 6, y: pad.t + 13, anchor: "end", txt: "Ramai & Lebih Telat", color: "#E11D48" }},
    {{ x: pad.l + plotW - 6, y: pad.t + plotH - 6, anchor: "end", txt: "Ramai & Lancar", color: "#0D9488" }},
    {{ x: pad.l + 6, y: pad.t + 13, anchor: "start", txt: "Sepi & Telat", color: "#D97706" }},
    {{ x: pad.l + 6, y: pad.t + plotH - 6, anchor: "start", txt: "Sepi & Lancar", color: "#64748B" }},
  ];
  qLabels.forEach(q => {{
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", q.x); t.setAttribute("y", q.y);
    t.setAttribute("text-anchor", q.anchor); t.setAttribute("font-size", "10.5");
    t.setAttribute("font-weight", "600"); t.setAttribute("fill", q.color);
    t.textContent = q.txt;
    svg.appendChild(t);
  }});

  // Pick up to 3 standout stations for direct clean labels (top 2 busiest + most delayed)
  const byX = [...pts].sort((a, b) => b.x - a.x);
  const byY = [...pts].sort((a, b) => b.y - a.y);
  const featured = new Set();
  if (byX[0]) featured.add(byX[0].label);
  if (byX[1]) featured.add(byX[1].label);
  if (byY[0]) featured.add(byY[0].label);

  const placedLabels = [];
  pts.forEach(p => {{
    const cx = xPos(p.x);
    const cy = yPos(p.y);

    const halo = document.createElementNS(ns, "circle");
    halo.setAttribute("cx", cx); halo.setAttribute("cy", cy);
    halo.setAttribute("r", "12"); halo.setAttribute("fill", p.color);
    halo.setAttribute("fill-opacity", "0.18"); halo.setAttribute("opacity", "0");
    halo.setAttribute("class", "pt-halo");
    svg.appendChild(halo);

    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", cx); c.setAttribute("cy", cy);
    c.setAttribute("r", "6");
    c.setAttribute("fill", p.color);
    c.setAttribute("fill-opacity", "0.84");
    c.setAttribute("stroke", "#FFFFFF");
    c.setAttribute("stroke-width", "1.6");
    c.setAttribute("class", "pt-dot");

    c.addEventListener("mouseenter", () => {{
      c.setAttribute("r", "8");
      c.setAttribute("fill-opacity", "1");
      halo.setAttribute("opacity", "1");
      const quadTxt = (p.x >= medX ? "Ramai" : "Sepi") + " & " + (p.y >= medY ? "Lebih Telat" : "Lancar");
      tooltip.innerHTML =
        `<div class="tt-name">${{p.label}}</div>` +
        `<div class="tt-boro">${{p.group}} · ${{quadTxt}}</div>` +
        `<div class="tt-row"><span>Penumpang/hari</span><span class="tt-val">${{fmtInt(p.x)}}</span></div>` +
        `<div class="tt-row"><span>Rata-rata telat</span><span class="tt-val">+${{p.y.toFixed(1).replace(".", ",")}} mnt</span></div>`;
      tooltip.classList.add("show");
      const ttW = tooltip.offsetWidth || 180;
      const tx = cx + 14 + ttW > W ? Math.max(6, cx - ttW - 14) : cx + 14;
      const ty = Math.max(6, Math.min(H - 86, cy - 28));
      tooltip.style.transform = `translate3d(${{tx}}px, ${{ty}}px, 0)`;
    }});
    c.addEventListener("mouseleave", () => {{
      c.setAttribute("r", "6");
      c.setAttribute("fill-opacity", "0.84");
      halo.setAttribute("opacity", "0");
      tooltip.classList.remove("show");
    }});
    svg.appendChild(c);

    if (featured.has(p.label)) {{
      const tooClose = placedLabels.some(pl => Math.hypot(pl[0] - cx, pl[1] - cy) < 42);
      if (!tooClose) {{
        placedLabels.push([cx, cy]);
        const lbl = document.createElementNS(ns, "text");
        const nearRight = cx > pad.l + plotW - 70;
        lbl.setAttribute("x", nearRight ? cx - 9 : cx + 9);
        lbl.setAttribute("y", cy + 3.5);
        lbl.setAttribute("text-anchor", nearRight ? "end" : "start");
        lbl.setAttribute("font-size", "10.5");
        lbl.setAttribute("font-weight", "600");
        lbl.setAttribute("fill", "#334155");
        lbl.style.pointerEvents = "none";
        lbl.textContent = p.short;
        svg.appendChild(lbl);
      }}
    }}
  }});
}}

const ro = new ResizeObserver(draw);
ro.observe(stage);
</script>
</body>
</html>"""
