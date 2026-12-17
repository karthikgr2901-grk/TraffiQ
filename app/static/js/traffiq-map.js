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
      map,
      setView(lat, lon, zoom = 12) {
        map.setCenter({ lat, lng: lon });
        map.setZoom(zoom);
      },
      toggleLayer(name, enabled) {
        vis[name] = Boolean(enabled);
        (buckets[name] || []).forEach((item) => item.setMap(enabled ? map : null));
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
        setView() {},
        toggleLayer() {},
        setCurrentLocationMarker() {},
        setLocationMarkers() {},
        setHotspotMarkers() {},
        setIncidentMarkers() {},
        drawRoute() {},
        clearRoutes() {},
        setEndpoints() {},
        fitAllRoutesAndEndpoints() {},
        invalidateSize() {},
        setTransportNetworkData() {},
        toggleTransportLayer() {},
        focusTransportStation() {},
      };
    }

    const map = L.map(containerId, { zoomControl: true }).setView(
      [options.lat || 12.9716, options.lon || 77.5946],
      options.zoom || 12
    );

    const tileUrl = options.tileUrl || 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
    const tileAttr = options.tileAttribution || '&copy; OpenStreetMap contributors';
    const baseLayer = L.tileLayer(tileUrl, { attribution: tileAttr, maxZoom: 19 }).addTo(map);

    if (!map.getPane('traffiqTransitBgPane')) {
      const bgPane = map.createPane('traffiqTransitBgPane');
      bgPane.style.zIndex = 415;
    }
    if (!map.getPane('traffiqRoutePane')) {
      const rtPane = map.createPane('traffiqRoutePane');
      rtPane.style.zIndex = 530;
    }

    const locationsGroup = L.layerGroup().addTo(map);
    const hotspotsGroup = L.layerGroup();
    const incidentsGroup = L.layerGroup().addTo(map);
    const routesGroup = L.layerGroup().addTo(map);
    const endpointsGroup = L.layerGroup().addTo(map);
    const userGroup = L.layerGroup().addTo(map);

    const transportGroups = {
      operational_metro: L.layerGroup(),
      upcoming_metro: L.layerGroup(),
      railways: L.layerGroup(),
      suburban_rail: L.layerGroup(),
      bus_stations: L.layerGroup(),
      railway_stations: L.layerGroup(),
    };
    const transportStationMarkers = [];
    let routeLatLngsAll = [];

    if (options.onMapClick) {
      map.on('click', (e) => options.onMapClick(e.latlng.lat, e.latlng.lng));
    }

    return {
      isFallback: false,
      provider: 'leaflet_osm',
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
          const rangeTxt = (m.interval_low !== null && m.interval_high !== null && m.interval_low !== undefined)
            ? `<div style="font-size:11px;color:#415966;">80% range: <strong class="tabular">${m.interval_low}–${m.interval_high}%</strong></div>`
            : '';
          const popupHtml = `
            <div style="min-width:175px;">
              <strong>${TraffiQ.escapeHtml(m.name)}</strong>
              ${m.road_name ? `<div style="font-size:11px;color:#526875;">${TraffiQ.escapeHtml(m.road_name)}</div>` : ''}
              <div style="margin:5px 0;">${TraffiQ.badgeHtml(m.category)} <span class="tabular"><strong>${scoreTxt}</strong></span></div>
              ${rangeTxt}
              ${m.hourly_jam_share_pct !== null && m.hourly_jam_share_pct !== undefined
                ? `<div style="font-size:11px;">BTP junction share: <strong>${m.hourly_jam_share_pct}%</strong></div>` : ''}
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
          pane: 'traffiqRoutePane',
          color,
          weight: dashed ? 4 : 5.5,
          opacity: 0.94,
          dashArray: dashed ? '8 6' : null,
        }).addTo(routesGroup);
        if (line.bringToFront) line.bringToFront();
        if (fit && latlngs.length) {
          map.fitBounds(line.getBounds(), { padding: [36, 36] });
        }
        return line;
      },
      setTransportNetworkData(data, onHubAction) {
        Object.values(transportGroups).forEach((g) => g.clearLayers());
        transportStationMarkers.length = 0;

        function popupHtmlWithActions(title, badge, linesHtml, ptObj) {
          const idBase = 'hubAct_' + Math.random().toString(36).slice(2, 9);
          setTimeout(() => {
            const oBtn = document.getElementById(idBase + '_orig');
            const dBtn = document.getElementById(idBase + '_dest');
            if (oBtn && onHubAction) oBtn.onclick = () => onHubAction('origin', ptObj);
            if (dBtn && onHubAction) dBtn.onclick = () => onHubAction('dest', ptObj);
          }, 0);
          return `
            <div style="min-width:195px;font-size:12px;">
              <div style="font-weight:700;color:#102838;">${TraffiQ.escapeHtml(title)}</div>
              ${badge ? `<div style="margin:3px 0;">${badge}</div>` : ''}
              <div style="color:#526875;font-size:11.5px;line-height:1.4;">${linesHtml}</div>
              ${onHubAction && ptObj && ptObj.allowSetEndpoints !== false ? `
                <div style="display:flex;gap:6px;margin-top:7px;">
                  <button type="button" id="${idBase}_orig" class="tq-btn tq-btn-secondary tq-btn-sm" style="padding:3px 7px;font-size:10.5px;">Set Origin</button>
                  <button type="button" id="${idBase}_dest" class="tq-btn tq-btn-primary tq-btn-sm" style="padding:3px 7px;font-size:10.5px;">Set Dest</button>
                </div>` : ''}
            </div>`;
        }

        // 1. Operational Namma Metro (Purple, Green, Yellow, Pink Elevated)
        const op = data.operational_metro || {};
        (op.lines || []).forEach((ln) => {
          const lls = (ln.coordinates || []).map((c) => [Number(c[1]), Number(c[0])]);
          if (lls.length < 2) return;
          L.polyline(lls, {
            pane: 'traffiqTransitBgPane',
            color: ln.colour || '#247EA0',
            weight: 3.5,
            opacity: 0.72,
          }).bindPopup(`<strong>Namma Metro — ${TraffiQ.escapeHtml(ln.name)}</strong><br/>Status: ${TraffiQ.escapeHtml(ln.status)}`).addTo(transportGroups.operational_metro);
        });
        (op.stations || []).forEach((st) => {
          const radius = st.is_interchange ? 6.5 : 4.2;
          const mk = L.circleMarker([st.lat, st.lon], {
            pane: 'traffiqTransitBgPane',
            radius,
            color: st.is_interchange ? '#102838' : '#FFFFFF',
            weight: st.is_interchange ? 2.5 : 1.5,
            fillColor: st.colour || '#247EA0',
            fillOpacity: 0.92,
          });
          const linesStr = (st.lines || []).join(', ');
          const badge = `<span style="display:inline-block;padding:1px 7px;border-radius:999px;font-size:10px;font-weight:700;background:${TraffiQ.escapeHtml(st.colour || '#247EA0')};color:#fff;">${TraffiQ.escapeHtml(linesStr || 'Metro')}${st.is_interchange ? ' · Interchange' : ''}</span>`;
          const info = `Operational BMRCL Station${st.is_interchange ? '<br/>Connects: ' + TraffiQ.escapeHtml(linesStr) : ''}`;
          mk.bindPopup(popupHtmlWithActions(st.name, badge, info, { label: `${st.name} Metro`, lat: st.lat, lon: st.lon, area: st.name }));
          mk.on('popupopen', () => {
            mk.setPopupContent(popupHtmlWithActions(st.name, badge, info, { label: `${st.name} Metro`, lat: st.lat, lon: st.lon, area: st.name }));
          });
          mk.addTo(transportGroups.operational_metro);
          transportStationMarkers.push({ key: `metro:${st.name}`, marker: mk, group: 'operational_metro', lat: st.lat, lon: st.lon });
        });

        // 2. Upcoming Metro Projects (Strictly non-routable dashed/dotted)
        const up = data.upcoming_metro || {};
        (up.corridors || []).forEach((c) => {
          const lls = (c.coordinates || []).map((p) => [Number(p[1]), Number(p[0])]);
          if (lls.length < 2) return;
          const isProp = c.stage === 'proposed';
          L.polyline(lls, {
            pane: 'traffiqTransitBgPane',
            color: c.colour || '#1976D2',
            weight: 3,
            opacity: isProp ? 0.55 : 0.78,
            dashArray: isProp ? '2 7' : '8 6',
          }).bindPopup(`<strong>${TraffiQ.escapeHtml(c.name)}</strong><br/>${TraffiQ.escapeHtml(c.status_label)}<br/><em>${TraffiQ.escapeHtml(c.geometry_note)}</em><br/>Source: ${TraffiQ.escapeHtml(c.source)}`).addTo(transportGroups.upcoming_metro);
        });
        (up.stations || []).forEach((st) => {
          const mk = L.circleMarker([st.lat, st.lon], {
            pane: 'traffiqTransitBgPane',
            radius: 4.5,
            color: st.colour || '#1976D2',
            weight: 2,
            dashArray: '3 2',
            fillColor: '#FFFFFF',
            fillOpacity: 0.9,
          });
          const badge = `<span style="display:inline-block;padding:1px 7px;border-radius:999px;font-size:10px;font-weight:700;background:#FFF4E5;color:#794E0C;border:1px solid #D6A047;">Upcoming · Not Routable</span>`;
          const info = `Line: ${TraffiQ.escapeHtml(st.line)}<br/>Status: ${TraffiQ.escapeHtml(st.status)}${st.expected ? '<br/>Target: ' + TraffiQ.escapeHtml(st.expected) : ''}<br/>Source: ${TraffiQ.escapeHtml(st.source || 'BMRCL')}<br/><strong style="color:#842121;">Not available for current journeys.</strong>`;
          mk.bindPopup(popupHtmlWithActions(st.name, badge, info, { allowSetEndpoints: false }));
          mk.addTo(transportGroups.upcoming_metro);
          transportStationMarkers.push({ key: `upcoming:${st.name}`, marker: mk, group: 'upcoming_metro', lat: st.lat, lon: st.lon });
        });

        // 3. Conventional Indian Railways (SWR) Corridors
        const rwy = data.railways || {};
        (rwy.corridors || []).forEach((c) => {
          const lls = (c.coordinates || []).map((p) => [Number(p[1]), Number(p[0])]);
          if (lls.length < 2) return;
          L.polyline(lls, {
            pane: 'traffiqTransitBgPane',
            color: '#475569',
            weight: 2.8,
            opacity: 0.78,
            dashArray: '6 4',
          }).bindPopup(`<strong>${TraffiQ.escapeHtml(c.name)}</strong><br/>${TraffiQ.escapeHtml(c.status_label)}<br/>Source: ${TraffiQ.escapeHtml(c.source)}`).addTo(transportGroups.railways);
        });

        // 4. K-RIDE Bengaluru Suburban Railway Project (BSRP - 0 km operational)
        const sub = data.suburban_rail || {};
        (sub.corridors || []).forEach((c) => {
          const lls = (c.coordinates || []).map((p) => [Number(p[1]), Number(p[0])]);
          if (lls.length < 2) return;
          L.polyline(lls, {
            pane: 'traffiqTransitBgPane',
            color: c.colour || '#7C3AED',
            weight: 3,
            opacity: 0.72,
            dashArray: c.stage === 'under_construction' ? '10 6' : '3 6',
          }).bindPopup(`<strong>BSRP ${TraffiQ.escapeHtml(c.name)}</strong><br/>Status: ${TraffiQ.escapeHtml(c.status_label)}<br/><em>${TraffiQ.escapeHtml(c.geometry_note)}</em><br/><strong style="color:#842121;">Not available for current journeys.</strong>`).addTo(transportGroups.suburban_rail);
        });

        // 5. Major Bus Stations & TTMCs
        (data.bus_stations || []).forEach((b) => {
          const icon = L.divIcon({
            className: 'tq-hub-pin-wrap',
            html: `<div style="background:#1D7A74;color:#fff;border:2px solid #fff;border-radius:6px;padding:1px 5px;font-size:10px;font-weight:700;box-shadow:0 2px 6px rgba(16,40,56,0.3);">BUS</div>`,
            iconSize: [34, 18],
            iconAnchor: [17, 9],
          });
          const mk = L.marker([b.lat, b.lon], { icon, pane: 'traffiqTransitBgPane' });
          const badge = `<span style="display:inline-block;padding:1px 7px;border-radius:999px;font-size:10px;font-weight:700;background:#E2F4F2;color:#144F4B;">${TraffiQ.escapeHtml(b.operator)}</span>`;
          const info = `${TraffiQ.escapeHtml(b.location)}<br/>Connections: ${TraffiQ.escapeHtml(b.connections)}`;
          mk.bindPopup(popupHtmlWithActions(b.name, badge, info, { label: b.name, lat: b.lat, lon: b.lon, area: b.location }));
          mk.on('popupopen', () => {
            mk.setPopupContent(popupHtmlWithActions(b.name, badge, info, { label: b.name, lat: b.lat, lon: b.lon, area: b.location }));
          });
          mk.addTo(transportGroups.bus_stations);
          transportStationMarkers.push({ key: `bus:${b.name}`, marker: mk, group: 'bus_stations', lat: b.lat, lon: b.lon });
        });

        // 6. Major Railway Stations
        (data.railway_stations || []).forEach((r) => {
          const bg = r.is_major ? '#102838' : '#475569';
          const icon = L.divIcon({
            className: 'tq-hub-pin-wrap',
            html: `<div style="background:${bg};color:#fff;border:2px solid #fff;border-radius:6px;padding:1px 5px;font-size:10px;font-weight:700;box-shadow:0 2px 6px rgba(16,40,56,0.3);">${TraffiQ.escapeHtml(r.code || 'RAIL')}</div>`,
            iconSize: [36, 18],
            iconAnchor: [18, 9],
          });
          const mk = L.marker([r.lat, r.lon], { icon, pane: 'traffiqTransitBgPane' });
          const badge = `<span style="display:inline-block;padding:1px 7px;border-radius:999px;font-size:10px;font-weight:700;background:#E9EEF2;color:#102838;">SWR Code: ${TraffiQ.escapeHtml(r.code || 'N/A')}</span>`;
          const info = `Connections: ${TraffiQ.escapeHtml(r.connections || 'Indian Railways')}<br/>Source: ${TraffiQ.escapeHtml(r.source || 'SWR')}`;
          mk.bindPopup(popupHtmlWithActions(r.name, badge, info, { label: `${r.name} (${r.code})`, lat: r.lat, lon: r.lon, area: r.name }));
          mk.on('popupopen', () => {
            mk.setPopupContent(popupHtmlWithActions(r.name, badge, info, { label: `${r.name} (${r.code})`, lat: r.lat, lon: r.lon, area: r.name }));
          });
          mk.addTo(transportGroups.railway_stations);
          transportStationMarkers.push({ key: `rail:${r.name}`, marker: mk, group: 'railway_stations', lat: r.lat, lon: r.lon });
        });
      },
      toggleTransportLayer(layerKey, enabled) {
        const grp = transportGroups[layerKey];
        if (!grp) return;
        if (enabled && !map.hasLayer(grp)) map.addLayer(grp);
        if (!enabled && map.hasLayer(grp)) map.removeLayer(grp);
      },
      focusTransportStation(key) {
        const hit = transportStationMarkers.find((x) => x.key === key);
        if (!hit) return;
        if (hit.group && transportGroups[hit.group] && !map.hasLayer(transportGroups[hit.group])) {
          map.addLayer(transportGroups[hit.group]);
        }
        map.flyTo([hit.lat, hit.lon], 14, { duration: 0.55 });
        setTimeout(() => { if (hit.marker && hit.marker.openPopup) hit.marker.openPopup(); }, 300);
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
