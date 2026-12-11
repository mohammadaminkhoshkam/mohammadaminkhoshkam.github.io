(function () {
  const alpha = document.getElementById("eye-alpha");
  const span = document.getElementById("eye-span");
  const output = document.getElementById("eye-reading");
  const canvas = document.getElementById("eye-canvas");
  const context = canvas.getContext("2d");
  if (!context) {
    output.textContent = "The figure could not be displayed.";
    return;
  }

  fetch("eye-model.json")
    .then(function (response) {
      if (!response.ok) throw new Error("Simulation data unavailable");
      return response.json();
    })
    .then(function (model) {
      function draw() {
        const selected = model[alpha.value + "/" + span.value];
        const styles = getComputedStyle(canvas);
        const width = canvas.clientWidth;
        const height = canvas.clientHeight;
        const scale = window.devicePixelRatio || 1;
        canvas.width = Math.round(width * scale);
        canvas.height = Math.round(height * scale);
        context.scale(scale, scale);
        const left = 44;
        const right = width - 18;
        const top = 14;
        const bottom = height - 33;
        const x = t => left + t * (right - left) / 2;
        const y = amplitude => top + (1.7 - amplitude) * (bottom - top) / 3.4;
        context.font = "12px sans-serif";
        context.fillStyle = styles.getPropertyValue("--text-dim").trim();
        context.strokeStyle = styles.getPropertyValue("--border").trim();

        for (const amplitude of [-1, 0, 1]) {
          context.beginPath();
          context.moveTo(left, y(amplitude));
          context.lineTo(right, y(amplitude));
          context.stroke();
          context.fillText(String(amplitude), 16, y(amplitude) + 4);
        }
        for (const t of [0, 1, 2]) {
          context.beginPath();
          context.moveTo(x(t), top);
          context.lineTo(x(t), bottom);
          context.stroke();
          context.fillText(String(t), x(t) - 3, bottom + 15);
        }
        context.textAlign = "center";
        context.fillText("Time (symbol periods)", x(1), height - 5);
        context.save();
        context.beginPath();
        context.rect(left, top, right - left, bottom - top);
        context.clip();
        context.strokeStyle = styles.getPropertyValue("--accent").trim();
        context.globalAlpha = 0.2;
        for (const trace of selected.traces) {
          context.beginPath();
          context.moveTo(x(0), y(trace[0]));
          for (let i = 1; i < trace.length; i++) {
            context.lineTo(x(2 * i / (trace.length - 1)), y(trace[i]));
          }
          context.stroke();
        }
        context.restore();
        const reading = "Opening " + selected.opening.toFixed(3) + " · Width " +
          selected.width_ts.toFixed(2) + " Tₛ";
        if (output.textContent !== reading) output.textContent = reading;
      }

      alpha.disabled = span.disabled = false;
      alpha.addEventListener("change", draw);
      span.addEventListener("change", draw);
      new ResizeObserver(draw).observe(canvas);
      new MutationObserver(draw).observe(document.documentElement, {
        attributes: true, attributeFilter: ["data-theme"]
      });
      draw();
    })
    .catch(function () {
      output.textContent = "Simulation data could not be loaded.";
    });
})();
