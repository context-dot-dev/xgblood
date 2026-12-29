// Preorder encoding of the first tree in the M5 Max flight model. A dot is a leaf.
const tree = document.querySelector("#tree")
const nodes = "xxxxxx..x..xx..x..xxx..x..xx..x..xxxx..x..xx..x..xxx..x..xx..x..xxxxx..x..xx..x..xxx..x..xx..x..xxx.x..x.x..xx.x..."
const route = "010111"
let position = 0

function draw(tag, attrs) {
  const element = document.createElementNS(tree.namespaceURI, tag)
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value)
  tree.append(element)
  return element
}

const points = []
let trace = "M20 221"
function branch(x, y, span, path) {
  const leaf = nodes[position++] === "."
  const active = route.startsWith(path)
  points.push({ x, y, active, leaf, depth: path.length })
  if (leaf) return
  for (const side of [0, 1]) {
    const next = path + side
    const target = y + (side ? span : -span)
    const curve = `C${x + 41} ${y} ${x + 45} ${target} ${x + 86} ${target}`
    draw("path", { d: `M${x} ${y}` + curve, fill: "none", stroke: "#a5a9b3",
      "stroke-width": 2.6 - path.length * 0.28 })
    if (route.startsWith(next)) trace += curve
    branch(x + 86, target, span / 2, next)
  }
}
branch(20, 221, 108, "")
draw("path", { d: trace, fill: "none", stroke: "#cf1238", "stroke-width": 4 })
for (const { x, y, active, leaf, depth } of points) {
  const r = (active ? 9 : 7) - depth * 0.9
  const fill = active ? "#cf1238" : "#353640"
  draw("circle", { cx: x, cy: y, r, fill })
  if (!leaf) draw("circle", { cx: x, cy: y, r: r * 0.48, fill: "#fafaf8" })
  if (active && leaf) draw("circle", { cx: x, cy: y, r: 13, fill: "#cf1238", opacity: 0.2 })
}
if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
  const pulse = draw("circle", { r: 5, fill: "#cf1238", stroke: "#fff", "stroke-width": 2 })
  const motion = draw("animateMotion", { path: trace, dur: "3s", repeatCount: "indefinite" })
  pulse.append(motion)
}

// Median microseconds per warm call from evidence/heldout/run1/flights.
const flight = {
  Python: { 1: [148.37, 35.78], 32: [789.18, 396.89], 1024: [17974.41, 12408.56] },
  Native: { 1: [83.16, 172.04, 75.93, 34.54], 32: [706.74, 5108.54, 1937.98, 391.41],
    1024: [17653.04, 162911.22, 60731.67, 12378.60] }
}
const byId = id => document.getElementById(id)
function compare() {
  const api = byId("api").value
  const values = flight[api][byId("batch").value]
  const python = api === "Python"
  const names = python ? ["XGBoost", "XGBlood"] : ["XGBoost", "Treelite GTIL", "TL2cgen", "XGBlood"]
  byId("speed").textContent = (values[0] / values.at(-1)).toFixed(2) + "×"
  byId("cost").textContent = python
    ? "Both Python calls include output allocation. The baseline uses Booster.inplace_predict on the same float32 arrays."
    : "Native calls use different input handling. XGBoost parses the array interface, TL2cgen reads a prepared matrix and XGBlood writes to a supplied buffer."
  byId("chart").replaceChildren(...values.map((value, i) => {
    const bar = document.createElement("div")
    bar.className = "bar"
    const line = document.createElement("i")
    line.style.width = (100 * value / Math.max(...values)) + "%"
    const time = document.createElement("b")
    time.textContent = value < 1000 ? value.toFixed(2) + " µs" : (value / 1000).toFixed(2) + " ms"
    bar.append(names[i], line, time)
    return bar
  }))
}
byId("api").onchange = byId("batch").onchange = compare
compare()

// Medians of three paired p50 ratios, grouped by thread budget.
const ratios = {
  "NYC flights": [[3.33,1.95,1.35],[3.36,1.97,1.41]],
  "Diamonds": [[5.73,3.51,1.80],[5.44,3.51,1.97]],
  "Clinic visits": [[12.35,4.23,1.87],[12.64,4.29,2.25]],
  "Movies": [[1.41,0.88,0.67],[1.45,0.90,0.67]],
  "Bird strikes": [[3.09,1.53,1.13],[3.11,1.62,1.21]],
  "MovieLens": [[4.77,2.13,1.26],[4.84,2.16,1.32]],
  "Reviews": [[1.80,0.93,0.51],[1.79,0.96,0.38]],
  "Births": [[3.29,3.15,1.72],[3.44,3.15,1.95]]
}
function showTable() {
  const body = byId("measurements")
  body.replaceChildren()
  for (const [name, timings] of Object.entries(ratios)) {
    const row = body.insertRow()
    const label = document.createElement("th")
    label.scope = "row"
    label.textContent = name
    row.append(label)
    for (const value of timings[byId("threads").selectedIndex]) {
      const cell = row.insertCell()
      cell.textContent = value.toFixed(2) + "×"
      if (value < 1) cell.className = "loss"
    }
  }
}
byId("threads").onchange = showTable
showTable()

const dialog = document.querySelector("dialog")
const video = document.querySelector("video")
byId("play").onclick = () => {
  dialog.showModal()
  video.play().catch(() => video.focus())
}
byId("close").onclick = () => dialog.close()
dialog.onclose = () => video.pause()
