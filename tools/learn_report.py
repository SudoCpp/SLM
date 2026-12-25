#!/usr/bin/env python3
"""Make one HTML page that shows how a model learned and how it "looks" at a sentence.

    bin/stacked_gpt --data data/mix.txt ... | tee logs/run1.log
    bin/stacked_gpt --load m.bin --explain "User: hi" --explain-json logs/hi.json

    python3 tools/learn_report.py logs/run1.log [logs/run2.log ...] --explain logs/hi.json -o report.html

Logs and --explain are both optional, but give at least one. Several logs are drawn on the same charts, so runs can
be compared. The page needs no server and no internet: open it in a browser."""
import argparse, json, os, re, sys

LINE = re.compile(r"\[d(\d+)\] step (\d+).*? lr ([\d.eE+-]+).*? loss ([\d.]+)(?: \(conf ([\d.]+)%)?")

def read_log(path):
    points, done, previous = [], 0, 0
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if not m:
            continue
        step = int(m[2])
        if step < previous:          # a new stage starts counting from 1 again
            done += previous
        previous = step
        val = re.search(r" val ([\d.]+)", line)
        norm = re.search(r"gnorm ([\d.]+)", line)
        points.append({"step": done + step, "layers": int(m[1]), "lr": float(m[3]), "loss": float(m[4]),
                       "conf": float(m[5]) if m[5] else None,
                       "val": float(val[1]) if val else None, "gnorm": float(norm[1]) if norm else None})
    return {"name": os.path.basename(path), "points": points}

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model learning report</title>
<style>
body{font-family:system-ui,sans-serif;max-width:960px;margin:0 auto;padding:16px;background:#fff;color:#111}
h2{margin-top:32px;border-bottom:1px solid #ccc}
p.help{color:#555}
svg{max-width:100%;height:auto}
.scroll{overflow-x:auto}
table{border-collapse:collapse}
td,th{padding:3px 8px;text-align:left;font-size:14px}
.cell{width:18px;height:18px;min-width:18px;padding:0;border:1px solid #eee}
.token{font-family:monospace;white-space:pre}
.bar{height:12px;background:#2563eb}
select{font-size:15px;margin-right:12px}
</style></head><body>
<h1>Model learning report</h1>
<div id="training"></div>
<div id="inside"></div>
<script>
const DATA = __DATA__;
const COLORS = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"];
const el = (tag, parent, text) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; parent.appendChild(e); return e; };
const svg = (tag, parent, attrs, text) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  parent.appendChild(e); return e;
};

function chart(parent, title, help, series) {
  const all = series.flatMap(s => s.points);
  if (!all.length) return;
  el("h3", parent, title); el("p", parent, help).className = "help";
  const W = 900, H = 260, L = 70, B = 30;
  const xmax = Math.max(...all.map(p => p[0])), ys = all.map(p => p[1]);
  let lo = Math.min(...ys), hi = Math.max(...ys); if (hi === lo) hi = lo + 1;
  const X = v => L + v / (xmax || 1) * (W - L - 10), Y = v => H - B - (v - lo) / (hi - lo) * (H - B - 10);
  const s = svg("svg", parent, {viewBox: `0 0 ${W} ${H}`, width: W, height: H});
  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * i / 4, x = xmax * i / 4;
    svg("line", s, {x1: L, x2: W - 10, y1: Y(v), y2: Y(v), stroke: "#ddd"});
    svg("text", s, {x: L - 6, y: Y(v) + 4, "text-anchor": "end", "font-size": 11}, v.toPrecision(3));
    svg("text", s, {x: X(x), y: H - 10, "text-anchor": "middle", "font-size": 11}, Math.round(x));
  }
  series.forEach((line, i) => {
    svg("polyline", s, {fill: "none", stroke: line.color, "stroke-width": 2, "stroke-dasharray": line.dash || "",
                        points: line.points.map(p => X(p[0]) + "," + Y(p[1])).join(" ")});
    line.points.forEach(p => svg("title", svg("circle", s, {cx: X(p[0]), cy: Y(p[1]), r: 3, fill: line.color}), {}, `${line.name}: step ${p[0]}, ${p[1]}`));
  });
  const legend = el("div", parent);
  series.forEach(line => { const t = el("span", legend, (line.dash ? "- - " : "—— ") + line.name + "   "); t.style.color = line.color; });
}

const runs = DATA.runs.filter(r => r.points.length);
if (runs.length) {
  const root = document.getElementById("training");
  el("h2", root, "1. How it learned");
  const series = (key, dash, label) => runs.map((r, i) => ({name: r.name + (label || ""), color: COLORS[i % COLORS.length], dash,
    points: r.points.filter(p => p[key] !== null).map(p => [p.step, p[key]])}));
  chart(root, "Loss", "How wrong the guesses are; lower is better. Solid: training text. Dashed: held-out text. If solid keeps falling while dashed rises, the model is memorizing.",
        series("loss", "", " training").concat(series("val", "6 4", " validation")));
  chart(root, "Confidence (%)", "The probability given to the correct token, on average.", series("conf"));
  chart(root, "Learning rate", "The size of each correction: a short warm-up, then a slow decrease.", series("lr"));
  chart(root, "Gradient size", "How strongly the weights are being pushed. Sudden spikes mean unstable training.", series("gnorm"));
}

const ex = DATA.explain;
if (ex) {
  const visible = t => t.replace(/ /g, "\u00b7");              // show spaces as a raised dot
  ex.tokens = ex.tokens.map(visible);
  [...ex.layers, ex.next].forEach(list => list.forEach(row => row[0] = visible(row[0])));
  const root = document.getElementById("inside");
  el("h2", root, "2. Inside one sentence");
  el("h3", root, "Attention heatmap");
  el("p", root, "Each row is a token doing the looking; each column is a token being looked at. Darker means more attention. The upper right is empty because a token cannot see the future. With sparse attention, long sentences also have gaps: distant tokens are skipped. A raised dot stands for a space. Attention shows where the model looked, not why it answered.").className = "help";
  const layer = el("select", root), head = el("select", root), grid = el("div", root); grid.className = "scroll";
  const note = el("p", root, "Point at a square to read its value.");
  ex.attention.forEach((_, i) => el("option", layer, "Layer " + (i + 1)).value = i);
  el("option", head, "All heads (average)").value = -1;
  ex.attention[0].forEach((_, i) => el("option", head, "Head " + (i + 1)).value = i);
  const draw = () => {
    grid.textContent = "";
    const heads = ex.attention[layer.value], n = ex.tokens.length, h = Number(head.value);
    const weight = (r, c) => h < 0 ? heads.reduce((a, m) => a + m[r][c], 0) / heads.length : heads[h][r][c];
    const table = el("table", grid), top = el("tr", table); el("th", top, "");
    ex.tokens.forEach((t, i) => { const th = el("th", top, t); th.className = "token"; th.style.writingMode = "vertical-rl"; });
    for (let r = 0; r < n; r++) {
      const tr = el("tr", table); el("th", tr, ex.tokens[r]).className = "token";
      for (let c = 0; c < n; c++) {
        const w = weight(r, c), td = el("td", tr); td.className = "cell";
        td.style.background = `rgba(37,99,235,${Math.sqrt(w)})`;
        td.onmouseenter = () => note.textContent = `"${ex.tokens[r]}" gives ${(100 * w).toFixed(1)}% of its attention to "${ex.tokens[c]}"`;
      }
    }
  };
  layer.onchange = head.onchange = draw; draw();

  const oddsTable = (parent, rows) => {
    const table = el("table", parent);
    rows.forEach(([name, token, probability]) => {
      const tr = el("tr", table); el("td", tr, name); el("td", tr, token).className = "token";
      el("td", tr, (100 * probability).toFixed(1) + "%");
      el("div", el("td", tr)).className = "bar"; tr.lastChild.firstChild.style.width = 300 * probability + "px";
    });
  };
  el("h3", root, "The guess after each layer");
  el("p", root, "What the model would say if it stopped there. Watch the answer form.").className = "help";
  oddsTable(root, ex.layers.map((g, i) => ["after layer " + (i + 1), g[0][0], g[0][2]]));
  el("h3", root, "Most likely next tokens");
  el("p", root, "Scores turned into probabilities (softmax, temperature 1).").className = "help";
  oddsTable(root, ex.next.map(([token, score, probability]) => ["score " + score.toFixed(2), token, probability]));
}
</script></body></html>
"""

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="*"); p.add_argument("--explain"); p.add_argument("-o", "--output", default="report.html")
    args = p.parse_args()
    if not args.logs and not args.explain:
        p.error("give a training log, --explain FILE.json, or both")
    data = {"runs": [read_log(path) for path in args.logs], "explain": json.load(open(args.explain)) if args.explain else None}
    for run in data["runs"]:
        if not run["points"]:
            print(f"warning: no training lines found in {run['name']}", file=sys.stderr)
    # "</" is escaped so that text from the model can never end the <script> block early
    open(args.output, "w").write(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    print(f"wrote {args.output}: {sum(len(r['points']) for r in data['runs'])} log points{', with attention' if args.explain else ''}")
