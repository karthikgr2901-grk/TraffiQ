/* TraffiQ Core Frontend Utilities, City Context, Search, and Safe DOM Helpers */
window.TraffiQ = (function () {
  const CITY_STORAGE_KEY = 'traffiq_selected_city';
  const controllers = new Map();

  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function badgeHtml(cat) {
    const c = String(cat || 'UNKNOWN').toUpperCase();
    const cls = ['LOW', 'NEUTRAL', 'MODERATE', 'HIGH', 'CRITICAL', 'MEDIUM'].includes(c) ? (c === 'MODERATE' ? 'NEUTRAL' : c) : 'UNKNOWN';
    const labelMap = { LOW: 'Low', NEUTRAL: 'Moderate', MODERATE: 'Moderate', HIGH: 'High', CRITICAL: 'Critical', MEDIUM: 'Medium' };
    const iconMap = { LOW: '●', NEUTRAL: '▲', MODERATE: '▲', HIGH: '◆', CRITICAL: '⚠', MEDIUM: '■' };
    const txt = labelMap[c] || c;
    const ico = iconMap[c] || '○';
    return `<span class="tq-badge tq-badge-${cls}" role="status" aria-label="Congestion ${escapeHtml(txt)}"><span aria-hidden="true">${ico}</span> ${escapeHtml(txt.toUpperCase())}</span>`;
  }

  function categoryColor(cat) {
    const c = String(cat || 'UNKNOWN').toUpperCase();
    if (c === 'LOW') return '#29956A';
    if (c === 'NEUTRAL') return '#D69B32';
    if (c === 'HIGH' || c === 'CRITICAL') return '#C94C4C';
    return '#8B9BA5';
  }

  function getSelectedCity() {
    return 'bengaluru';
  }

  function setSelectedCity(_cityId) {
    localStorage.setItem(CITY_STORAGE_KEY, 'bengaluru');
    window.dispatchEvent(new CustomEvent('traffiq:city-changed', { detail: { cityId: 'bengaluru' } }));
  }

  async function apiFetch(url, options = {}, abortKey = null) {
    let ctrl = null;
    if (abortKey) {
      if (controllers.has(abortKey)) {
        controllers.get(abortKey).abort(new DOMException('Superseded by newer request', 'AbortError'));
      }
      ctrl = new AbortController();
      controllers.set(abortKey, ctrl);
      options.signal = ctrl.signal;
    }
    const headers = Object.assign({ 'Accept': 'application/json' }, options.headers || {});
    const csrfMeta = document.querySelector('meta[name="csrf-token"]');
    if (csrfMeta && options.method && options.method.toUpperCase() !== 'GET') {
      headers['X-CSRF-Token'] = csrfMeta.getAttribute('content');
    }
    options.headers = headers;
    try {
      const resp = await fetch(url, options);
      const contentType = resp.headers.get('content-type') || '';
      const data = contentType.includes('application/json') ? await resp.json() : await resp.text();
      if (!resp.ok) {
        const msg = (data && data.error) ? data.error : `Request failed (${resp.status})`;
        throw new Error(msg);
      }
      return data;
    } catch (err) {
      if (err && (err.name === 'AbortError' || (ctrl && ctrl.signal.aborted))) {
        const abortErr = new Error('Request superseded');
        abortErr.name = 'AbortError';
        abortErr.isAborted = true;
        throw abortErr;
      }
      throw err;
    } finally {
      if (abortKey && ctrl && controllers.get(abortKey) === ctrl) {
        controllers.delete(abortKey);
      }
    }
  }

  function skeletonHtml(lines = 3) {
    let out = '<div aria-busy="true" aria-label="Loading">';
    for (let i = 0; i < lines; i++) {
      const w = 95 - (i % 3) * 18;
      out += `<div class="tq-skeleton" style="width:${w}%"></div>`;
    }
    return out + '</div>';
  }

  function istNowParts() {
    try {
      const now = new Date();
      const fmtDate = new Intl.DateTimeFormat('en-CA', {
        timeZone: 'Asia/Kolkata', year: 'numeric', month: '2-digit', day: '2-digit',
      }).format(now);
      const hrStr = new Intl.DateTimeFormat('en-GB', {
        timeZone: 'Asia/Kolkata', hour: '2-digit', hour12: false,
      }).format(now);
      let hr = parseInt(hrStr, 10);
      if (isNaN(hr) || hr === 24) hr = 0;
      return { date: fmtDate, hour: hr };
    } catch (_e) {
      const d = new Date();
      const y = d.getFullYear();
      const m = String(d.getMonth() + 1).padStart(2, '0');
      const day = String(d.getDate()).padStart(2, '0');
      return { date: `${y}-${m}-${day}`, hour: d.getHours() };
    }
  }

  function todayIso() {
    return istNowParts().date;
  }

  function currentIstHour() {
    return istNowParts().hour;
  }

  function formatHour12h(hr) {
    const h = ((parseInt(hr, 10) || 0) % 24 + 24) % 24;
    const suffix = h < 12 ? 'AM' : 'PM';
    const h12 = (h % 12) === 0 ? 12 : (h % 12);
    return `${h12}:00 ${suffix}`;
  }

  function formatHourBucket12h(hr) {
    const startH = ((parseInt(hr, 10) || 0) % 24 + 24) % 24;
    const endH = (startH + 1) % 24;
    return `${formatHour12h(startH)} - ${formatHour12h(endH)}`;
  }

  function formatShortIstDay(dateIso) {
    if (!dateIso) return '';
    try {
      const dt = new Date(`${String(dateIso).slice(0, 10)}T12:00:00+05:30`);
      return new Intl.DateTimeFormat('en-IN', {
        timeZone: 'Asia/Kolkata', weekday: 'short', day: 'numeric', month: 'short',
      }).format(dt);
    } catch (_e) {
      return String(dateIso);
    }
  }

  function nextFullIstDateAndHour() {
    const now = istNowParts();
    const nextH = now.hour + 1;
    if (nextH < 24) {
      return { date: now.date, hour: nextH };
    }
    try {
      const baseDt = new Date(`${now.date}T12:00:00+05:30`);
      baseDt.setUTCDate(baseDt.getUTCDate() + 1);
      const nextDate = new Intl.DateTimeFormat('en-CA', {
        timeZone: 'Asia/Kolkata', year: 'numeric', month: '2-digit', day: '2-digit',
      }).format(baseDt);
      return { date: nextDate, hour: 0 };
    } catch (_e) {
      return { date: now.date, hour: 23 };
    }
  }

  function populateHourSelect12h(selectEl, selectedHour, bucketMode = true) {
    if (!selectEl) return;
    const selVal = String(selectedHour !== undefined && selectedHour !== null ? selectedHour : nextFullIstDateAndHour().hour);
    let html = '';
    for (let h = 0; h < 24; h++) {
      const lbl = bucketMode ? formatHourBucket12h(h) : formatHour12h(h);
      html += `<option value="${h}">${escapeHtml(lbl)}</option>`;
    }
    selectEl.innerHTML = html;
    selectEl.value = selVal;
  }

  function currentIstTime() {
    try {
      const now = new Date();
      return new Intl.DateTimeFormat('en-IN', {
        timeZone: 'Asia/Kolkata', hour: 'numeric', minute: '2-digit', hour12: true,
      }).format(now).toUpperCase();
    } catch (_e) {
      return formatHour12h(new Date().getHours());
    }
  }

  function requestCurrentLocation({ interactive = false, highAccuracy = false } = {}) {
    return new Promise((resolve) => {
      if (!navigator.geolocation) {
        resolve({ status: 'unsupported', notice: 'Browser geolocation is unavailable; enter a Bengaluru location manually.' });
        return;
      }
      if (!interactive && !highAccuracy && sessionStorage.getItem('traffiq_geo_denied') === '1') {
        resolve({ status: 'skipped_denied', notice: 'Location access was previously declined; enter an origin manually.' });
        return;
      }
      navigator.geolocation.getCurrentPosition(
        async (pos) => {
          try {
            sessionStorage.removeItem('traffiq_geo_denied');
            const lat = pos.coords.latitude;
            const lon = pos.coords.longitude;
            const acc = pos.coords.accuracy;
            const nearest = await apiFetch(`/api/location/nearest?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}&reverse=1`);
            const out = Object.assign({ status: 'ok', lat, lon, accuracy_m: acc }, nearest);
            window.dispatchEvent(new CustomEvent('traffiq:geolocation-resolved', { detail: out }));
            resolve(out);
          } catch (err) {
            resolve({ status: 'error', notice: `Unable to match location: ${err.message}` });
          }
        },
        (err) => {
          if (err && err.code === 1) {
            sessionStorage.setItem('traffiq_geo_denied', '1');
            resolve({ status: 'denied', notice: 'Location permission denied; enter an origin manually.' });
          } else if (err && err.code === 3) {
            resolve({ status: 'timeout', notice: 'Location request timed out; enter an origin manually.' });
          } else {
            resolve({ status: 'unavailable', notice: 'Current location unavailable; enter an origin manually.' });
          }
        },
        {
          enableHighAccuracy: Boolean(highAccuracy),
          timeout: highAccuracy ? 10000 : 7000,
          maximumAge: highAccuracy ? 60000 : 180000,
        }
      );
    });
  }

  function initGlobalControls() {
    const sel = document.getElementById('globalCitySelect');
    if (sel) {
      sel.value = getSelectedCity();
      sel.addEventListener('change', () => setSelectedCity(sel.value));
    }

    const dtPill = document.getElementById('globalTimeContext');
    if (dtPill) {
      const now = new Date();
      dtPill.textContent = new Intl.DateTimeFormat('en-IN', {
        timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short', year: 'numeric',
        hour: 'numeric', minute: '2-digit', hour12: true,
      }).format(now).toUpperCase() + ' IST';
    }

    // Global search with debounce
    const searchInput = document.getElementById('globalLocationSearch');
    const searchResults = document.getElementById('globalSearchResults');
    if (searchInput && searchResults) {
      let timer = null;
      searchInput.addEventListener('input', () => {
        clearTimeout(timer);
        const q = searchInput.value.trim();
        if (q.length < 2) {
          searchResults.style.display = 'none';
          searchResults.innerHTML = '';
          return;
        }
        timer = setTimeout(async () => {
          try {
            const res = await apiFetch('/api/geocode', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ city_id: getSelectedCity(), query: q, limit: 6 }),
            }, 'global-geocode');
            if (!res.results || !res.results.length) {
              searchResults.innerHTML = '<div class="tq-search-item">No matching locations in selected city</div>';
            } else {
              searchResults.innerHTML = res.results.map(r => `
                <button type="button" class="tq-search-item" data-area="${escapeHtml(r.area_name)}" data-lat="${r.lat}" data-lon="${r.lon}">
                  <strong>${escapeHtml(r.label)}</strong>
                  <span style="display:block;font-size:11px;color:#52636D;">${escapeHtml(r.source)}</span>
                </button>
              `).join('');
            }
            searchResults.style.display = 'block';
          } catch (_err) {
            searchResults.style.display = 'none';
          }
        }, 280);
      });

      searchResults.addEventListener('click', (e) => {
        const btn = e.target.closest('.tq-search-item');
        if (!btn || !btn.dataset.area) return;
        searchResults.style.display = 'none';
        searchInput.value = btn.dataset.area;
        window.dispatchEvent(new CustomEvent('traffiq:location-selected', {
          detail: {
            areaName: btn.dataset.area,
            lat: parseFloat(btn.dataset.lat),
            lon: parseFloat(btn.dataset.lon),
          },
        }));
      });

      document.addEventListener('click', (e) => {
        if (!searchInput.contains(e.target) && !searchResults.contains(e.target)) {
          searchResults.style.display = 'none';
        }
      });
    }
  }

  function initLiquidGlassInteractions() {
    const canHover = window.matchMedia && window.matchMedia('(hover: hover)').matches;
    const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!canHover || reduceMotion) return;

    let rafId = null;
    document.addEventListener('mousemove', (e) => {
      const card = e.target.closest('.tq-tilt-card');
      if (!card) return;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        const rect = card.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const px = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const py = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        const ry = ((px - 0.5) * 4.4).toFixed(2);
        const rx = ((0.5 - py) * 3.6).toFixed(2);
        card.style.setProperty('--rx', `${rx}deg`);
        card.style.setProperty('--ry', `${ry}deg`);
        card.style.setProperty('--gx', `${(px * 100).toFixed(1)}%`);
        card.style.setProperty('--gy', `${(py * 100).toFixed(1)}%`);
      });
    });

    document.addEventListener('mouseout', (e) => {
      const card = e.target.closest('.tq-tilt-card');
      if (card && (!e.relatedTarget || !card.contains(e.relatedTarget))) {
        card.style.setProperty('--rx', '0deg');
        card.style.setProperty('--ry', '0deg');
      }
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    initGlobalControls();
    initLiquidGlassInteractions();
  });

  return {
    escapeHtml,
    badgeHtml,
    categoryColor,
    getSelectedCity,
    setSelectedCity,
    apiFetch,
    skeletonHtml,
    todayIso,
    currentIstHour,
    currentIstTime,
    formatHour12h,
    formatHourBucket12h,
    formatShortIstDay,
    nextFullIstDateAndHour,
    populateHourSelect12h,
    requestCurrentLocation,
  };
})();
