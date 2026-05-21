const canvas = document.getElementById("slate");
const ctx = canvas.getContext("2d");

ctx.lineWidth = 6;
ctx.lineCap = "round";
ctx.strokeStyle = "white";

let drawing = false;

canvas.addEventListener("mousedown", () => drawing = true);
canvas.addEventListener("mouseup", () => {
  drawing = false;
  ctx.beginPath();
});
canvas.addEventListener("mousemove", draw);

function draw(e) {
  if (!drawing) return;

  const rect = canvas.getBoundingClientRect();
  ctx.lineTo(e.clientX - rect.left, e.clientY - rect.top);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(e.clientX - rect.left, e.clientY - rect.top);
}

function clearCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  document.getElementById("results").innerHTML = "";
  document.getElementById("status").innerHTML = "";
}

async function sendToAPI() {
  const status = document.getElementById("status");
  const results = document.getElementById("results");

  // ✅ Check if canvas is empty
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const hasInk = pixels.some(v => v !== 0);

  if (!hasInk) {
    status.innerHTML = "✏️ Write something first";
    return;
  }

  status.innerHTML = "Predicting...";
  results.innerHTML = "";

  // ✅ SEND ONLY BASE64 (IMPORTANT)
  const image = canvas.toDataURL("image/png").split(",")[1];

  try {
    const res = await fetch("/api/guess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image })
    });

    const data = await res.json();
    status.innerHTML = "";

    if (!data.suggestions) {
      results.innerHTML = "❌ Prediction failed";
      console.error(data);
      return;
    }

    results.innerHTML = data.suggestions
      .map(s => `<div>${s.word} (${Math.round(s.score * 100)}%)</div>`)
      .join("");

  } catch (err) {
    status.innerHTML = "";
    results.innerHTML = "❌ Server error";
    console.error(err);
  }
}
