/* TraffiQ Interactive Map Abstraction (Google Maps Platform Road + TrafficLayer & OpenStreetMap/Leaflet Fallback) */
window.TraffiQMap = (function () {
  let googlePromise = null;

  function loadGoogleMapsSdk(browserKey) {
    if (window.google && window.google.maps) {
      return Promise.resolve(true);
    }
    if (googlePromise) return googlePromise;
    googlePromise = new Promise((resolve) => {
      const cbName = '__traffiqGoogleInit_' + Date.now();
      const timeout = setTimeout(() => resolve(false), 7000);
      window[cbName] = function () {
        clearTimeout(timeout);
        try { delete window[cbName]; } catch (_e) {}
        resolve(Boolean(window.google && window.google.maps));
      };
      window.gm_authFailure = function () {
        clearTimeout(timeout);
        resolve(false);
      };
      const script = document.createElement('script');
      script.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(browserKey)}&libraries=places&callback=${cbName}&loading=async`;
      script.async = true;
      script.defer = true;
      script.onerror = () => {
        clearTimeout(timeout);
        resolve(false);
      };
      document.head.appendChild(script);
    });
    return googlePromise;
  }

  function createGoogleController(containerId, options) {
    const el = document.getElementById(containerId);
    const map = new window.google.maps.Map(el, {
      center: { lat: options.lat || 12.9716, lng: options.lon || 77.5946 },
      zoom: options.zoom || 12,
      mapTypeId: 'roadmap',
      mapTypeControl: false, // Satellite permanently disabled per TraffiQ design
      streetViewControl: false,
      fullscreenControl: false,
    });
    const trafficLayer = new window.google.maps.TrafficLayer();
    let trafficEnabled = false;
    const infoWin = new window.google.maps.InfoWindow();

    const buckets = {
      locationsGroup: [],
      hotspotsGroup: [],
      incidentsGroup: [],
      routesGroup: [],
      endpointsGroup: [],
    };
    let routeCoordsAll = [];
    const vis = {
      locationsGroup: true,
      hotspotsGroup: false,
      incidentsGroup: true,
    };
    let userLocMarker = null;

    if (options.onMapClick) {
      map.addListener('click', (ev) => options.onMapClick(ev.latLng.lat(), ev.latLng.lng()));
    }

    function clearBucket(name) {
      (buckets[name] || []).forEach((item) => item.setMap(null));
      buckets[name] = [];
    }

    return {
      isFallback: false,
      provider: 'google',
      googleTrafficSupported: true,
      map,
      setView(lat, lon, zoom = 12) {
        map.setCenter({ lat, lng: lon });
        map.setZoom(zoom);
      },
      toggleLayer(name, enabled) {
        vis[name] = Boolean(enabled);
        (buckets[name] || []).forEach((item) => item.setMap(enabled ? map : null));
      },
      setTrafficLayer(enabled) {
        trafficEnabled = Boolean(enabled);
        trafficLayer.setMap(trafficEnabled ? map : null);
        return true;
      },
      setCurrentLocationMarker(lat, lon, label = 'Your Current Location') {
        if (userLocMarker) userLocMarker.setMap(null);
        userLocMarker = new window.google.maps.Marker({
          position: { lat, lng: lon },
          map,
          title: label,
          icon: {
            path: window.google.maps.SymbolPath.CIRCLE,
            scale: 9,
            fillColor: '#247A97',
            fillOpacity: 1,
            strokeColor: '#FFFFFF',
            strokeWeight: 3,
          },
        });
        userLocMarker.addListener('click', () => {
          infoWin.setContent(`<div style="color:#142A35;"><strong>${TraffiQ.escapeHtml(label)}</strong></div>`);
          infoWin.open(map, userLocMarker);
        });
      },
      setLocationMarkers(markers, onSelect) {
        clearBucket('locationsGroup');
        markers.forEach((m) => {
          const color = TraffiQ.categoryColor(m.category);
          const mk = new window.google.maps.Marker({
            position: { lat: m.lat, lng: m.lon },
            map: vis.locationsGroup ? map : null,
            title: m.name,
            icon: {
              path: window.google.maps.SymbolPath.CIRCLE,
              scale: 9,
              fillColor: color,
              fillOpacity: 0.92,
              strokeColor: '#142B38',
              strokeWeight: 2,
            },
          });
          const scoreTxt = m.predicted_score !== null && m.predicted_score !== undefined ? `${m.predicted_score}%` : 'N/A';
          const popupHtml = `
            <div style="min-width:175px;color:#142A35;">
              <strong>${TraffiQ.escapeHtml(m.name)}</strong>
              ${m.road_name ? `<div style="font-size:11px;color:#526875;">${TraffiQ.escapeHtml(m.road_name)}</div>` : ''}
              <div style="margin:5px 0;">${TraffiQ.badgeHtml(m.category)} <span class="tabular">${scoreTxt}</span></div>
              ${m.hourly_jam_share_pct !== null && m.hourly_jam_share_pct !== undefined
                ? `<div style="font-size:11px;">Hourly junction jam share: <strong>${m.hourly_jam_share_pct}%</strong></div>` : ''}
            </div>`;
          mk.addListener('click', () => {
            infoWin.setContent(popupHtml);
            infoWin.open(map, mk);
            if (onSelect) onSelect(m);
          });
          buckets.locationsGroup.push(mk);
        });
      },
      setHotspotMarkers(hotspots) {
        clearBucket('hotspotsGroup');
        hotspots.forEach((h) => {
          if (h.lat === undefined || h.lon === undefined) return;
          const isSevere = String(h.cluster_label || '').includes('Severe') || String(h.cluster_label || '').includes('HIGH');
          const c = isSevere ? '#C94C4C' : '#D69B32';
          const mk = new window.google.maps.Marker({
            position: { lat: h.lat, lng: h.lon },
            map: vis.hotspotsGroup ? map : null,
            icon: {
              path: window.google.maps.SymbolPath.CIRCLE,
              scale: 5,
              fillColor: c,
              fillOpacity: 0.72,
              strokeColor: c,
              strokeWeight: 1,
            },
          });
          mk.addListener('click', () => {
            infoWin.setContent(`
              <div style="color:#142A35;">
                <strong>${TraffiQ.escapeHtml(h.name)}</strong><br/>
                Rank #${h.hotspot_rank || '-'} | ${TraffiQ.escapeHtml(h.cluster_label || '')}<br/>
                ${h.jam_share_pct !== undefined ? `Jam Share: ${h.jam_share_pct}% (Peak ${h.peak_jam_share_pct}%)` : `Congestion: ${h.congestion_pct}%`}
              </div>`);
            infoWin.open(map, mk);
          });
          buckets.hotspotsGroup.push(mk);
        });
      },
      setIncidentMarkers(incidents) {
        clearBucket('incidentsGroup');
        incidents.forEach((inc) => {
          if (inc.latitude === null || inc.longitude === null || inc.latitude === undefined) return;
          const mk = new window.google.maps.Marker({
            position: { lat: Number(inc.latitude), lng: Number(inc.longitude) },
            map: vis.incidentsGroup ? map : null,
            label: { text: '!', color: '#FFFFFF', fontWeight: '700' },
            icon: {
              path: window.google.maps.SymbolPath.CIRCLE,
              scale: 10,
              fillColor: '#C94C4C',
              fillOpacity: 0.95,
              strokeColor: '#142B38',
              strokeWeight: 2,
            },
          });
          mk.addListener('click', () => {
            infoWin.setContent(`
              <div style="max-width:240px;color:#142A35;">
                <strong>${TraffiQ.escapeHtml(inc.title)}</strong><br/>
                <span>${TraffiQ.escapeHtml(inc.category)} | ${TraffiQ.escapeHtml(inc.affected_area)}</span><br/>
                <span style="font-size:11px;">${TraffiQ.escapeHtml(inc.description)}</span>
              </div>`);
            infoWin.open(map, mk);
          });
          buckets.incidentsGroup.push(mk);
        });
      },
      clearRoutes() {
        clearBucket('routesGroup');
        clearBucket('endpointsGroup');
        routeCoordsAll = [];
      },
      setEndpoints(originPt, destPt) {
        clearBucket('endpointsGroup');
        [
          { pt: originPt, label: 'A', title: (originPt && originPt.label) || 'Origin (A)', color: '#29956A' },
          { pt: destPt, label: 'B', title: (destPt && destPt.label) || 'Destination (B)', color: '#C94C4C' },
        ].forEach((ep) => {
          if (!ep.pt || ep.pt.lat === undefined || ep.pt.lon === undefined) return;
          const pos = { lat: Number(ep.pt.lat), lng: Number(ep.pt.lon) };
          routeCoordsAll.push(pos);
          const mk = new window.google.maps.Marker({
            position: pos,
            map,
            title: ep.title,
            label: { text: ep.label, color: '#FFFFFF', fontWeight: '700' },
            icon: {
              path: window.google.maps.SymbolPath.CIRCLE,
              scale: 12,
              fillColor: ep.color,
              fillOpacity: 1,
              strokeColor: '#FFFFFF',
              strokeWeight: 2.5,
            },
          });
          mk.addListener('click', () => {
            infoWin.setContent(`<div style="color:#142A35;"><strong>${TraffiQ.escapeHtml(ep.label)}: ${TraffiQ.escapeHtml(ep.title)}</strong></div>`);
            infoWin.open(map, mk);
          });
          buckets.endpointsGroup.push(mk);
        });
      },
      drawRoute(geojsonGeometry, color = '#247A97', dashed = false, fit = false) {
        if (!geojsonGeometry || !geojsonGeometry.coordinates) return null;
        const path = geojsonGeometry.coordinates.map((c) => ({ lat: Number(c[1]), lng: Number(c[0]) }));
        path.forEach((p) => routeCoordsAll.push(p));
        const line = new window.google.maps.Polyline({
          path,
          geodesic: true,
          strokeColor: color,
          strokeOpacity: dashed ? 0.78 : 0.92,
          strokeWeight: dashed ? 4 : 5,
          map,
        });
        buckets.routesGroup.push(line);
        if (fit && path.length) {
          const bounds = new window.google.maps.LatLngBounds();
          path.forEach((p) => bounds.extend(p));
          map.fitBounds(bounds, 36);
        }
        return line;
      },
      fitAllRoutesAndEndpoints() {
        if (!routeCoordsAll.length) return;
        const bounds = new window.google.maps.LatLngBounds();
        routeCoordsAll.forEach((p) => bounds.extend(p));
        map.fitBounds(bounds, 40);
      },
      invalidateSize() {
        window.google.maps.event.trigger(map, 'resize');
      },
    };
  }

  function createLeafletController(containerId, options = {}) {
    const el = document.getElementById(containerId);
    if (!el) return null;

    if (typeof window.L === 'undefined') {
      el.innerHTML = `
        <div class="tq-notice tq-notice-warn" style="margin:14px;">
          Interactive map tiles could not be loaded (offline or blocked CDN).
          Traffic coordinates, predictions, and route metrics remain available in the tabular views.
        </div>`;
      return {
        isFallback: true,
        provider: 'none',
        googleTrafficSupported: false,
        setView() {},
        toggleLayer() {},
        setTrafficLayer() { return false; },
        setCurrentLocationMarker() {},
        setLocationMarkers() {},
        setHotspotMarkers() {},
        setIncidentMarkers() {},
        drawRoute() {},
        clearRoutes() {},
        setEndpoints() {},
        fitAllRoutesAndEndpoints() {},
        invalidateSize() {},
      };
    }

    const map = L.map(containerId, { zoomControl: true }).setView(
      [options.lat || 12.9716, options.lon || 77.5946],
      options.zoom || 12
    );

    const tileUrl = options.tileUrl || 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
    const tileAttr = options.tileAttribution || '&copy; OpenStreetMap contributors';
    const baseLayer = L.tileLayer(tileUrl, { attribution: tileAttr, maxZoom: 19 }).addTo(map);

    const locationsGroup = L.layerGroup().addTo(map);
    const hotspotsGroup = L.layerGroup();
    const incidentsGroup = L.layerGroup().addTo(map);
    const routesGroup = L.layerGroup().addTo(map);
    const endpointsGroup = L.layerGroup().addTo(map);
    const userGroup = L.layerGroup().addTo(map);
    let routeLatLngsAll = [];

    if (options.onMapClick) {
      map.on('click', (e) => options.onMapClick(e.latlng.lat, e.latlng.lng));
    }

    return {
      isFallback: false,
      provider: 'leaflet_osm',
      googleTrafficSupported: false,
      map,
      baseLayer,
      groups: { locationsGroup, hotspotsGroup, incidentsGroup, routesGroup },
      setView(lat, lon, zoom = 12) {
        map.setView([lat, lon], zoom);
      },
      toggleLayer(name, enabled) {
        const grp = this.groups[name];
        if (!grp) return;
        if (enabled && !map.hasLayer(grp)) map.addLayer(grp);
        if (!enabled && map.hasLayer(grp)) map.removeLayer(grp);
      },
      setTrafficLayer(_enabled) {
        return false; // Google TrafficLayer requires GOOGLE_MAPS_BROWSER_KEY
      },
      setCurrentLocationMarker(lat, lon, label = 'Your Current Location') {
        userGroup.clearLayers();
        const mk = L.circleMarker([lat, lon], {
          radius: 9,
          color: '#FFFFFF',
          weight: 3,
          fillColor: '#247A97',
          fillOpacity: 1,
        });
        mk.bindPopup(`<strong>${TraffiQ.escapeHtml(label)}</strong><div style="font-size:11px;">${lat.toFixed(4)}, ${lon.toFixed(4)}</div>`);
        mk.addTo(userGroup);
      },
      setLocationMarkers(markers, onSelect) {
        locationsGroup.clearLayers();
        markers.forEach((m) => {
          const color = TraffiQ.categoryColor(m.category);
          const circle = L.circleMarker([m.lat, m.lon], {
            radius: 8,
            color: '#142B38',
            weight: 1.5,
            fillColor: color,
            fillOpacity: 0.90,
          });
          const scoreTxt = m.predicted_score !== null && m.predicted_score !== undefined ? `${m.predicted_score}%` : 'N/A';
          const popupHtml = `
            <div style="min-width:170px;">
              <strong>${TraffiQ.escapeHtml(m.name)}</strong>
              ${m.road_name ? `<div style="font-size:11px;color:#526875;">${TraffiQ.escapeHtml(m.road_name)}</div>` : ''}
              <div style="margin:5px 0;">${TraffiQ.badgeHtml(m.category)} <span class="tabular">${scoreTxt}</span></div>
              ${m.hourly_jam_share_pct !== null && m.hourly_jam_share_pct !== undefined
                ? `<div style="font-size:11px;">Hourly junction jam share: <strong>${m.hourly_jam_share_pct}%</strong></div>` : ''}
            </div>`;
          circle.bindPopup(popupHtml);
          circle.on('click', () => {
            if (onSelect) onSelect(m);
          });
          circle.addTo(locationsGroup);
        });
      },
      setHotspotMarkers(hotspots) {
        hotspotsGroup.clearLayers();
        hotspots.forEach((h) => {
          if (h.lat === undefined || h.lon === undefined) return;
          const isSevere = String(h.cluster_label || '').includes('Severe') || String(h.cluster_label || '').includes('HIGH');
          const c = isSevere ? '#C94C4C' : '#D69B32';
          const marker = L.circleMarker([h.lat, h.lon], {
            radius: 5,
            color: c,
            weight: 1,
            fillColor: c,
            fillOpacity: 0.68,
          });
          marker.bindPopup(`
            <strong>${TraffiQ.escapeHtml(h.name)}</strong><br/>
            Rank #${h.hotspot_rank || '-'} | ${TraffiQ.escapeHtml(h.cluster_label || '')}<br/>
            ${h.jam_share_pct !== undefined ? `Jam Share: ${h.jam_share_pct}% (Peak ${h.peak_jam_share_pct}%)` : `Congestion: ${h.congestion_pct}%`}
          `);
          marker.addTo(hotspotsGroup);
        });
      },
      setIncidentMarkers(incidents) {
        incidentsGroup.clearLayers();
        incidents.forEach((inc) => {
          if (inc.latitude === null || inc.longitude === null || inc.latitude === undefined) return;
          const icon = L.divIcon({
            className: 'tq-incident-pin',
            html: `<div style="background:#C94C4C;color:#fff;border:2px solid #142B38;border-radius:4px;padding:1px 5px;font-size:10px;font-weight:700;white-space:nowrap;">! ${TraffiQ.escapeHtml(inc.severity)}</div>`,
            iconSize: [60, 20],
          });
          const m = L.marker([inc.latitude, inc.longitude], { icon });
          m.bindPopup(`
            <strong>${TraffiQ.escapeHtml(inc.title)}</strong><br/>
            <span>${TraffiQ.escapeHtml(inc.category)} | ${TraffiQ.escapeHtml(inc.affected_area)}</span><br/>
            <span style="font-size:11px;">${TraffiQ.escapeHtml(inc.description)}</span>
          `);
          m.addTo(incidentsGroup);
        });
      },
      clearRoutes() {
        routesGroup.clearLayers();
        endpointsGroup.clearLayers();
        routeLatLngsAll = [];
      },
      setEndpoints(originPt, destPt) {
        endpointsGroup.clearLayers();
        [
          { pt: originPt, label: 'A', title: (originPt && originPt.label) || 'Origin (A)', color: '#29956A' },
          { pt: destPt, label: 'B', title: (destPt && destPt.label) || 'Destination (B)', color: '#C94C4C' },
        ].forEach((ep) => {
          if (!ep.pt || ep.pt.lat === undefined || ep.pt.lon === undefined) return;
          const ll = [Number(ep.pt.lat), Number(ep.pt.lon)];
          routeLatLngsAll.push(ll);
          const icon = L.divIcon({
            className: 'tq-endpoint-pin-wrap',
            html: `<div class="tq-endpoint-pin" style="background:${ep.color};">${ep.label}</div>`,
            iconSize: [28, 28],
            iconAnchor: [14, 14],
          });
          const mk = L.marker(ll, { icon, zIndexOffset: 700 });
          mk.bindPopup(`<strong>${ep.label}: ${TraffiQ.escapeHtml(ep.title)}</strong>`);
          mk.addTo(endpointsGroup);
        });
      },
      drawRoute(geojsonGeometry, color = '#247A97', dashed = false, fit = false) {
        if (!geojsonGeometry || !geojsonGeometry.coordinates) return;
        const latlngs = geojsonGeometry.coordinates.map(c => [Number(c[1]), Number(c[0])]);
        latlngs.forEach((ll) => routeLatLngsAll.push(ll));
        const line = L.polyline(latlngs, {
          color,
          weight: dashed ? 4 : 5,
          opacity: 0.9,
          dashArray: dashed ? '8 6' : null,
        }).addTo(routesGroup);
        if (fit && latlngs.length) {
          map.fitBounds(line.getBounds(), { padding: [36, 36] });
        }
        return line;
      },
      fitAllRoutesAndEndpoints() {
        if (!routeLatLngsAll.length) return;
        const bounds = L.latLngBounds(routeLatLngsAll);
        if (bounds.isValid()) {
          map.fitBounds(bounds, { padding: [38, 38], maxZoom: 16 });
        }
      },
      invalidateSize() {
        setTimeout(() => map.invalidateSize(), 120);
      },
    };
  }

  async function createMapAsync(containerId, options = {}) {
    if (options.provider === 'google' && options.googleMapsBrowserKey) {
      const ok = await loadGoogleMapsSdk(options.googleMapsBrowserKey);
      if (ok && window.google && window.google.maps) {
        return createGoogleController(containerId, options);
      }
    }
    return createLeafletController(containerId, options);
  }

  function createMap(containerId, options = {}) {
    return createLeafletController(containerId, options);
  }

  return { createMap, createMapAsync };
})();
