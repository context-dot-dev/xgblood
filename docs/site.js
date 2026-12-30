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
  "NYC flights": [[3.30,2.44,1.74],[3.29,2.43,1.71]],
  "Diamonds": [[5.56,3.28,1.70],[5.46,3.29,1.82]],
  "Clinic visits": [[11.87,4.01,3.16],[11.74,4.05,2.68]],
  "Movies": [[2.19,4.52,3.23],[2.13,4.51,2.98]],
  "Bird strikes": [[3.20,2.25,1.69],[3.23,2.38,1.74]],
  "MovieLens": [[4.68,2.80,2.01],[4.70,2.81,1.97]],
  "Reviews": [[3.86,3.20,2.33],[3.78,3.20,2.36]],
  "Births": [[3.39,3.11,1.72],[3.39,3.12,1.89]]
}
const original = {
  "Chicago taxi tips": [[15.41,4.85,1.63],[17.87,6.35,1.59]],
  "Hotel room rates": [[4.12,2.62,0.99],[4.37,2.68,0.85]],
  "Grant acceptance": [[7.93,4.14,1.42],[6.35,4.18,1.14]],
  "R package checks": [[2.86,3.92,2.18],[3.53,3.28,2.18]],
  "Loan grades": [[4.28,3.72,2.27],[5.13,3.78,2.08]],
  "Electricity demand": [[3.30,3.15,1.78],[3.60,3.54,1.70]],
  "Storm winds": [[13.87,4.05,1.43],[16.09,4.51,1.22]],
  "Home runs": [[4.60,3.30,1.39],[4.91,3.50,1.37]],
  "Lecture ranking": [[5.76,4.18,4.61],[5.55,4.26,2.77]],
  "Seattle pet names": [[6.60,6.83,8.74],[7.43,7.07,6.38]]
}
const followup = {
  "Chicago taxi tips": [[20.65,5.75,1.54],[20.43,5.62,1.23]],
  "Hotel room rates": [[3.67,3.53,1.38],[5.43,4.30,1.03]],
  "Grant acceptance": [[6.25,3.98,1.67],[7.33,4.08,1.17]],
  "R package checks": [[2.79,4.08,2.77],[2.90,3.69,1.67]],
  "Loan grades": [[4.17,3.95,2.29],[3.88,3.75,2.38]],
  "Electricity demand": [[3.12,3.30,1.77],[3.82,3.81,1.60]],
  "Storm winds": [[9.32,3.50,1.37],[10.51,3.92,1.29]],
  "Home runs": [[4.78,3.22,1.40],[5.17,3.53,1.08]],
  "Lecture ranking": [[6.04,4.27,5.83],[6.41,4.47,2.24]],
  "Seattle pet names": [[4.79,6.25,8.47],[5.83,6.46,7.76]]
}
const release = {
  "Chicago taxi tips": [[15.81,4.81,1.50],[18.23,5.30,1.54]],
  "Hotel room rates": [[3.51,2.95,1.37],[3.76,2.90,1.68]],
  "Grant acceptance": [[6.22,3.98,1.62],[6.17,4.32,0.90]],
  "R package checks": [[2.42,3.59,2.26],[2.23,3.38,1.80]],
  "Loan grades": [[4.25,3.69,2.28],[4.50,3.92,2.11]],
  "Electricity demand": [[3.15,3.06,1.90],[2.55,3.59,1.64]],
  "Storm winds": [[10.09,3.74,1.51],[12.05,3.99,0.88]],
  "Home runs": [[4.16,3.71,1.52],[4.52,4.05,1.24]],
  "Lecture ranking": [[4.29,4.05,5.24],[4.90,4.21,4.30]],
  "Seattle pet names": [[5.51,6.27,8.80],[4.88,6.50,5.41]]
}
const final = {
  "Chicago taxi tips": [[21.79,6.18,1.55],[24.26,7.04,1.63]],
  "Hotel room rates": [[3.10,2.78,1.41],[3.47,3.28,1.59]],
  "Grant acceptance": [[5.33,2.68,1.84],[6.36,3.36,1.84]],
  "R package checks": [[2.98,2.98,2.11],[3.12,2.94,1.84]],
  "Loan grades": [[4.36,3.79,2.30],[4.79,3.74,2.32]],
  "Electricity demand": [[3.10,3.19,1.68],[2.96,3.09,1.51]],
  "Storm winds": [[9.30,3.33,1.35],[9.85,3.91,1.44]],
  "Home runs": [[6.03,3.33,1.44],[6.29,3.69,1.14]],
  "Lecture ranking": [[4.52,4.33,5.31],[4.93,4.78,3.94]],
  "Seattle pet names": [[5.11,6.62,8.33],[5.37,6.62,6.60]]
}
function showTable(body, data, budget) {
  body.replaceChildren()
  for (const [name, timings] of Object.entries(data)) {
    const row = body.insertRow()
    const label = document.createElement("th")
    label.scope = "row"
    label.textContent = name
    row.append(label)
    for (const value of timings[budget.selectedIndex]) {
      const cell = row.insertCell()
      cell.textContent = value.toFixed(2) + "×"
      if (value < 1) cell.className = "loss"
    }
  }
}
byId("threads").onchange = () => showTable(byId("measurements"), ratios, byId("threads"))
byId("threads").onchange()
function showUnseen() {
  const runs = { original, followup, release, final }
  const selected = byId("run").value
  for (const name of Object.keys(runs)) byId(name).hidden = name !== selected
  showTable(byId("ten"), runs[selected], byId("budget"))
}
byId("run").onchange = byId("budget").onchange = showUnseen
showUnseen()

const dialog = document.querySelector("dialog")
const video = document.querySelector("video")
byId("play").onclick = () => {
  dialog.showModal()
  video.play().catch(() => video.focus())
}
byId("close").onclick = () => dialog.close()
dialog.onclose = () => video.pause()

for (const block of document.querySelectorAll("pre")) {
  const button = document.createElement("button")
  button.className = "copy"
  button.textContent = "Copy"
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(block.textContent)
      button.textContent = "Copied"
    } catch {
      const range = document.createRange()
      range.selectNodeContents(block)
      const selection = window.getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
      button.textContent = "Selected — copy manually"
    }
    setTimeout(() => { button.textContent = "Copy" }, 2500)
  }
  block.after(button)
}
