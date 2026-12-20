(function () {
  const explorer = document.getElementById('ber-explorer');
  const select = document.getElementById('ber-level');
  const canvas = document.getElementById('ber-canvas');
  const readout = document.getElementById('ber-readout');
  if (!explorer || !canvas || !select || !readout) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  function draw(series) {
    const width = canvas.width;
    const height = canvas.height;
    const scale = 55;
    const css = getComputedStyle(document.documentElement);
    ctx.fillStyle = css.getPropertyValue('--bg-elev').trim() || 'white';
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = css.getPropertyValue('--border').trim() || '#cbd5e1';
    ctx.beginPath();
    ctx.moveTo(width / 2, 20);
    ctx.lineTo(width / 2, height - 20);
    ctx.moveTo(width / 2 - 145, height / 2);
    ctx.lineTo(width / 2 + 145, height / 2);
    ctx.stroke();
    ctx.fillStyle = css.getPropertyValue('--text').trim() || '#172033';
    ctx.font = '14px system-ui';
    ctx.fillText('I', width / 2 + 150, height / 2 + 5);
    ctx.fillText('Q', width / 2 + 8, 25);
    ctx.fillStyle = '#0f7bdc';
    ctx.globalAlpha = 0.42;
    for (const [i, q] of series.points) {
      ctx.beginPath();
      ctx.arc(width / 2 + i * scale, height / 2 - q * scale, 2.2, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    readout.textContent = `BER ${series.ber.toExponential(3)} · ${series.errors.toLocaleString('en')} errors / ${series.bits.toLocaleString('en')} bits`;
  }

  fetch(explorer.dataset.source || 'img/report/ber-model.json')
    .then(response => {
      if (!response.ok) throw new Error('BER samples unavailable');
      return response.json();
    })
    .then(levels => {
      const refresh = () => draw(levels[select.value]);
      select.addEventListener('change', refresh);
      new MutationObserver(refresh).observe(document.documentElement, { attributeFilter: ['data-theme'] });
      refresh();
      explorer.hidden = false;
    })
    .catch(() => { explorer.hidden = true; });
})();
