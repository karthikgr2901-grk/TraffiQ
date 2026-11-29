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
    const cls = ['LOW', 'NEUTRAL', 'HIGH', 'CRITICAL', 'MEDIUM'].includes(c) ? c : 'UNKNOWN';
    return `<span class="tq-badge tq-badge-${cls}" role="status" aria-label="Status ${escapeHtml(c)}">${escapeHtml(c)}</span>`;
  }

  function categoryColor(cat) {
    const c = String(cat || 'UNKNOWN').toUpperCase();
    if (c === 'LOW') return '#33865B';
    if (c === 'NEUTRAL') return '#C68A28';
    if (c === 'HIGH' || c === 'CRITICAL') return '#BF4545';
    return '#88949C';
  }

  function getSelectedCity() {
    const urlParams = new URLSearchParams(window.location.search);
    const fromUrl = urlParams.get('city');
    if (fromUrl) {
      localStorage.setItem(CITY_STORAGE_KEY, fromUrl);
      return fromUrl;
    }
    const sel = document.getElementById('globalCitySelect');
    const saved = localStorage.getItem(CITY_STORAGE_KEY);
    if (sel && saved && Array.from(sel.options).some(o => o.value === saved)) {
      sel.value = saved;
      return saved;
    }
    return sel ? sel.value : 'bengaluru';
  }

  function setSelectedCity(cityId) {
    localStorage.setItem(CITY_STORAGE_KEY, cityId);
    const sel = document.getElementById('globalCitySelect');
    if (sel) sel.value = cityId;
    window.dispatchEvent(new CustomEvent('traffiq:city-changed', { detail: { cityId } }));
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

  function todayIso() {
    const d = new Date();
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, '0');
    const day = String(d.getDate()).padStart(2, '0');
    return `${y}-${m}-${day}`;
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
      dtPill.textContent = now.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }) +
        ' ' + now.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', hour12: false });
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

  document.addEventListener('DOMContentLoaded', initGlobalControls);

  return {
    escapeHtml,
    badgeHtml,
    categoryColor,
    getSelectedCity,
    setSelectedCity,
    apiFetch,
    skeletonHtml,
    todayIso,
  };
})();
