/* TraffiQ Charts Wrapper (Chart.js + Inline SVG Fallback) */
window.TraffiQCharts = (function () {
  const instances = new Map();

  function renderBarOrLine(containerId, labels, values, opts = {}) {
    const container = document.getElementById(containerId);
    if (!container) return;

    if (typeof window.Chart !== 'undefined') {
      container.style.position = 'relative';
      // Ensure canvas inside container
      let canvas = container.querySelector('canvas');
      if (!canvas) {
        container.innerHTML = '<canvas></canvas>';
        canvas = container.querySelector('canvas');
      }
      if (instances.has(containerId)) {
        instances.get(containerId).destroy();
      }
      const colors = opts.colors || values.map(() => opts.color || '#287B96');
      const chart = new Chart(canvas.getContext('2d'), {
        type: opts.type || 'bar',
        data: {
          labels,
          datasets: [{
            label: opts.label || 'Value',
            data: values,
            backgroundColor: opts.type === 'line' ? 'rgba(40,123,150,0.14)' : colors,
            borderColor: opts.type === 'line' ? (opts.color || '#287B96') : colors,
            borderWidth: opts.type === 'line' ? 2 : 1,
            fill: opts.type === 'line',
            tension: 0.25,
            pointRadius: opts.type === 'line' ? 2.5 : 0,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          devicePixelRatio: Math.max(window.devicePixelRatio || 1, 2),
          plugins: {
            legend: { display: Boolean(opts.showLegend) },
          },
          scales: {
            x: { ticks: { font: { size: 11 } }, grid: { display: false } },
            y: { beginAtZero: true, ticks: { font: { size: 11 } }, grid: { color: '#E2E8EC' } },
          },
        },
      });
      instances.set(containerId, chart);
      return;
    }

    // Crisp SVG fallback when offline
    const maxVal = Math.max(...values, 1);
    const w = 520, h = 170, pad = 26;
    const barW = Math.max(4, Math.floor((w - pad * 2) / Math.max(labels.length, 1)) - 2);
    let bars = '';
    values.forEach((v, i) => {
      const bh = Math.round(((v || 0) / maxVal) * (h - pad * 2));
      const x = pad + i * (barW + 2);
      const y = h - pad - bh;
      const fill = opts.colors ? opts.colors[i] : (opts.color || '#176B87');
      bars += `<rect x="${x}" y="${y}" width="${barW}" height="${bh}" fill="${fill}" rx="2"><title>${labels[i]}: ${v}</title></rect>`;
    });
    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:100%;" role="img" aria-label="${TraffiQ.escapeHtml(opts.label || 'Chart')}">${bars}</svg>`;
  }

  return { renderBarOrLine };
})();
