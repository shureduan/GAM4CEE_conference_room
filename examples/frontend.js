// Put this in your frontend. The default API allows localhost ports 3000 and 5173.
export async function predictRoom({ K01, K02, K04 }, timestamp = new Date().toISOString()) {
  const response = await fetch("http://127.0.0.1:8000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ timestamp, grid: "cells", light: { kind: "sensors", unit: "adc", K01, K02, K04 } }),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  // data.pir_index[yIndex][xIndex] is the activity index.
  // data.activity_share[yIndex][xIndex] sums to 1 across the map when defined.
  // For canvas, invert the screen y direction: screenRow = 2 - yIndex.
  return data;
}
