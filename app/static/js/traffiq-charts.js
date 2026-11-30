/* TraffiQ Charts Wrapper (Chart.js w/ 80% CQR Confidence Band + Accessible SVG/Table Fallback) */
window.TraffiQCharts = (function () {
  const instances = new Map();

  function renderBarOrLine(containerId, labels, values, opts = {}) {
    const container = document.getElementById(containerId);
    if (!container) return;

    if (typeof window.Chart !== 'undefined') {
      container.style.position = 'relative';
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
            y: { beginAtZero: true, max: opts.yMax, ticks: { font: { size: 11 } }, grid: { color: '#E2E8EC' } },
          },
        },
      });
      instances.set(containerId, chart);
      return;
    }

    const maxVal = Math.max(...values, 1);
    const w = 520, h = 170, pad = 26;
    const barW = Math.max(4, Math.floor((w - pad * 2) / Math.max(labels.length, 1)) - 2);
    let bars = '';
    values.forEach((v, i) => {
      const bh = Math.round(((v || 0) / maxVal) * (h - pad * 2));
      const x = pad + i * (barW + 2);
      const y = h - pad - bh;
      const fill = opts.colors ? opts.colors[i] : (opts.color || '#176B87');
      bars += `<rect x="${x}" y="${y}" width="${barW}" height="${bh}" fill="${fill}" rx="2"><title>${TraffiQ.escapeHtml(labels[i])}: ${v}</title></rect>`;
    });
    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:100%;" role="img" aria-label="${TraffiQ.escapeHtml(opts.label || 'Chart')}">${bars}</svg>`;
  }

  function renderHourlyForecast(containerId, hourlyItems, opts = {}) {
    const container = document.getElementById(containerId);
    if (!container || !Array.isArray(hourlyItems) || !hourlyItems.length) return;

    const labels = hourlyItems.map((h) => h.label || TraffiQ.formatHour12h(h.hour));
    const expected = hourlyItems.map((h) => Number(h.expected_value !== undefined ? h.expected_value : h.score));
    const lowVals = hourlyItems.map((h) => Number(h.interval_low !== undefined ? h.interval_low : Math.max(0, (h.score || 0) - 12)));
    const highVals = hourlyItems.map((h) => Number(h.interval_high !== undefined ? h.interval_high : Math.min(100, (h.score || 0) + 12)));
    const selHour = opts.selectedHour !== undefined && opts.selectedHour !== null ? Number(opts.selectedHour) : null;

    if (typeof window.Chart !== 'undefined') {
      container.style.position = 'relative';
      let canvas = container.querySelector('canvas');
      if (!canvas) {
        container.innerHTML = '<canvas></canvas>';
        canvas = container.querySelector('canvas');
      }
      if (instances.has(containerId)) {
        instances.get(containerId).destroy();
      }
      const pointRadii = hourlyItems.map((h) => (selHour !== null && Number(h.hour) === selHour ? 5.5 : 2.5));
      const pointBg = hourlyItems.map((h) =>
        selHour !== null && Number(h.hour) === selHour ? '#10232E' : TraffiQ.categoryColor(h.band || h.category)
      );

      const chart = new Chart(canvas.getContext('2d'), {
        type: 'line',
        data: {
          labels,
          datasets: [
            {
              label: '80% Lower',
              data: lowVals,
              borderColor: 'rgba(36, 122, 151, 0.25)',
              backgroundColor: 'transparent',
              borderWidth: 1,
              borderDash: [4, 4],
              pointRadius: 0,
              tension: 0.28,
              fill: false,
            },
            {
              label: '80% Confidence Range',
              data: highVals,
              borderColor: 'rgba(36, 122, 151, 0.25)',
              backgroundColor: 'rgba(36, 122, 151, 0.14)',
              borderWidth: 1,
              borderDash: [4, 4],
              pointRadius: 0,
              tension: 0.28,
              fill: '-1',
            },
            {
              label: 'Expected Congestion (%)',
              data: expected,
              borderColor: '#1B6078',
              backgroundColor: '#1B6078',
              borderWidth: 2.5,
              pointRadius: pointRadii,
              pointBackgroundColor: pointBg,
              pointBorderColor: '#FFFFFF',
              pointBorderWidth: 1.5,
              tension: 0.28,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          devicePixelRatio: Math.max(window.devicePixelRatio || 1, 2),
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: {
              display: true,
              labels: {
                boxWidth: 12,
                font: { size: 11 },
                filter: (item) => item.text !== '80% Lower',
              },
            },
            tooltip: {
              backgroundColor: 'rgba(16, 35, 46, 0.94)',
              titleColor: '#F7FAFB',
              bodyColor: '#E1EDF2',
              padding: 10,
              cornerRadius: 8,
              callbacks: {
                title(items) {
                  if (!items.length) return '';
                  const idx = items[0].dataIndex;
                  const pt = hourlyItems[idx];
                  return pt.bucket_label || TraffiQ.formatHourBucket12h(pt.hour);
                },
                label(ctx) {
                  if (ctx.datasetIndex !== 2) return null;
                  const pt = hourlyItems[ctx.dataIndex];
                  const val = expected[ctx.dataIndex];
                  const lo = lowVals[ctx.dataIndex];
                  const hi = highVals[ctx.dataIndex];
                  const band = String(pt.band_label || pt.band || pt.category || '').replace('NEUTRAL', 'MODERATE');
                  return [
                    `Expected: ${val}% (${band})`,
                    `80% CQR range: ${lo}% – ${hi}%`,
                    `Source: ${pt.profile_source || 'Profile-based estimate'}`,
                  ];
                },
              },
            },
          },
          scales: {
            x: { ticks: { font: { size: 10.5 }, maxRotation: 0, autoSkip: true, maxTicksLimit: 8 }, grid: { display: false } },
            y: { beginAtZero: true, max: 100, ticks: { font: { size: 11 }, callback: (v) => `${v}%` }, grid: { color: 'rgba(195,211,220,0.45)' } },
          },
        },
      });
      instances.set(containerId, chart);
    } else {
      renderBarOrLine(containerId, labels, expected, {
        type: 'bar',
        yMax: 100,
        label: 'Expected Congestion (%)',
        colors: hourlyItems.map((h) => TraffiQ.categoryColor(h.band || h.category)),
      });
    }

    if (opts.tableContainerId) {
      const tb = document.getElementById(opts.tableContainerId);
      if (tb) {
        const rowsHtml = hourlyItems.map((h) => {
          const val = h.expected_value !== undefined ? h.expected_value : h.score;
          const lo = h.interval_low !== undefined ? h.interval_low : '-';
          const hi = h.interval_high !== undefined ? h.interval_high : '-';
          const b = h.band || h.category || 'UNKNOWN';
          return `
            <tr>
              <td>${TraffiQ.escapeHtml(h.bucket_label || TraffiQ.formatHourBucket12h(h.hour))}</td>
              <td class="tabular"><strong>${val}%</strong></td>
              <td class="tabular">${lo}–${hi}%</td>
              <td>${TraffiQ.badgeHtml(b)}</td>
            </tr>`;
        }).join('');
        tb.innerHTML = `
          <details class="tq-table-fallback">
            <summary>View accessible 24-hour data table (IST 12h)</summary>
            <div class="tq-table-wrap" style="margin-top:8px;">
              <table class="tq-table">
                <thead><tr><th>Hour Window (IST)</th><th>Expected</th><th>80% Range</th><th>Band</th></tr></thead>
                <tbody>${rowsHtml}</tbody>
              </table>
            </div>
          </details>`;
      }
    }
  }

  return { renderBarOrLine, renderHourlyForecast };
})();
