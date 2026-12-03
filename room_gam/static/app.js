let prediction = null;
const $ = (id) => document.getElementById(id);
function draw() {
  if (!prediction) return;
  const kind = $("display").value;
  const values = kind === "sd" ? prediction.uncertainty.sd : prediction[kind];
  const scale = kind === "activity_share" ? 100 : 1;
  const max = Math.max(...values.flat()) || 1;
  const canvas = $("map"), ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const ox = 45, oy = 30, width = 902, height = 246, cw = width / 11, ch = height / 3;
  for (let y = 0; y < 3; y++) for (let x = 0; x < 11; x++) {
    const q = values[y][x] / max;
    const start = [238, 243, 248], end = [27, 76, 118];
    ctx.fillStyle = `rgb(${start.map((c, i) => Math.round(c + (end[i] - c) * q)).join(",")})`;
    const px = ox + x*cw, py = oy + (2-y)*ch;
    ctx.fillRect(px, py, cw, ch);
    ctx.strokeStyle = "#ffffff"; ctx.strokeRect(px, py, cw, ch);
    ctx.fillStyle = q > .58 ? "white" : "#172d46";
    ctx.font = "15px system-ui"; ctx.textAlign = "center";
    ctx.fillText((values[y][x]*scale).toFixed(kind === "light_adc" ? 0 : 1), px+cw/2, py+ch/2+6);
  }
  ctx.fillStyle = "#42596f"; ctx.font = "13px system-ui"; ctx.textAlign = "center";
  for (let x=0; x<=11; x++) ctx.fillText(String(x), ox+x*cw, oy+height+20);
  for (let y=0; y<=3; y++) ctx.fillText(String(y), ox-18, oy+(3-y)*ch+4);
  ctx.fillText("x", ox+width/2, oy+height+48); ctx.fillText("y", 10, oy+height/2);
  $("range").textContent = `Color range: 0–${(max*scale).toFixed(1)}${kind === "activity_share" ? "%" : ""}`;
  const j = prediction.summary.chair_uniformity;
  $("metrics").textContent = `Chair uniformity: ${j === null ? "undefined" : j.toFixed(3)} · U = ${prediction.uncertainty.index.toFixed(3)}`;
}
async function run(event) {
  if (event) event.preventDefault();
  $("predict").disabled = true; $("status").className = ""; $("status").textContent = "Predicting…";
  try {
    const request = { light: {kind:"sensors",unit:"adc",K01:Number($("k01").value),K02:Number($("k02").value),K04:Number($("k04").value)}, grid:"cells" };
    if ($("timestamp").value.trim()) request.timestamp = $("timestamp").value.trim();
    const response = await fetch("/predict", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(request)});
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
    prediction = data; draw();
    $("status").textContent = `${data.local_timestamp} · hourly bin evaluated at ${data.effective_local_hour.toFixed(1)}h`;
    $("json").textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    $("status").className = "error"; $("status").textContent = error.message;
    prediction = null; $("map").getContext("2d").clearRect(0,0,1000,340);
    $("range").textContent = ""; $("metrics").textContent = ""; $("json").textContent = "";
  } finally { $("predict").disabled = false; }
}
$("controls").addEventListener("submit", run);
$("now").addEventListener("click", () => { $("timestamp").value = ""; run(); });
$("display").addEventListener("change", draw);
run();
