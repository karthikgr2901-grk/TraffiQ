/* TraffiQ Interactive Map Wrapper (Leaflet + Accessible Fallback) */
window.TraffiQMap = (function () {
  function createMap(containerId, options = {}) {
    const el = document.getElementById(containerId);
    if (!el) return null;

    if (typeof window.L === 'undefined') {
      el.innerHTML = `
        <div class="tq-notice tq-notice-warn" style="margin:14px;">
          Interactive Leaflet tile library could not be loaded (offline or blocked CDN).
          Traffic coordinates, predictions, and route metrics remain available in the tabular views below.
        </div>`;
      return {
        isFallback: true,
        setView() {},
        clearMarkers() {},
        setLocationMarkers() {},
        setHotspotMarkers() {},
        setIncidentMarkers() {},
        drawRoute() {},
        clearRoutes() {},
      };
    }

    const map = L.map(containerId, { zoomControl: true }).setView(
      [options.lat || 12.9716, options.lon || 77.5946],
      options.zoom || 12
    );

    const tileUrl = options.tileUrl || 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
    const tileAttr = options.tileAttribution || '&copy; OpenStreetMap contributors';
    const baseLayer = L.tileLayer(tileUrl, { attribution: tileAttr, maxZoom: 19 }).addTo(map);

    let satLayer = null;
    if (options.satelliteTileUrl) {
      satLayer = L.tileLayer(options.satelliteTileUrl, {
        attribution: options.satelliteAttribution || '',
        maxZoom: 19,
      });
    }

    const locationsGroup = L.layerGroup().addTo(map);
    const hotspotsGroup = L.layerGroup();
    const incidentsGroup = L.layerGroup().addTo(map);
    const routesGroup = L.layerGroup().addTo(map);

    if (options.onMapClick) {
      map.on('click', (e) => options.onMapClick(e.latlng.lat, e.latlng.lng));
    }

    return {
      isFallback: false,
      map,
      baseLayer,
      satLayer,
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
      setSatellite(enabled) {
        if (!satLayer) return false;
        if (enabled) {
          if (map.hasLayer(baseLayer)) map.removeLayer(baseLayer);
          satLayer.addTo(map);
        } else {
          if (map.hasLayer(satLayer)) map.removeLayer(satLayer);
          baseLayer.addTo(map);
        }
        return true;
      },
      setLocationMarkers(markers, onSelect) {
        locationsGroup.clearLayers();
        markers.forEach((m) => {
          const color = TraffiQ.categoryColor(m.category);
          const circle = L.circleMarker([m.lat, m.lon], {
            radius: 8,
            color: '#14232D',
            weight: 1.5,
            fillColor: color,
            fillOpacity: 0.88,
          });
          const scoreTxt = m.predicted_score !== null && m.predicted_score !== undefined ? `${m.predicted_score}%` : 'N/A';
          const popupHtml = `
            <div style="min-width:170px;">
              <strong>${TraffiQ.escapeHtml(m.name)}</strong>
              ${m.road_name ? `<div style="font-size:11px;color:#52636D;">${TraffiQ.escapeHtml(m.road_name)}</div>` : ''}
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
          const marker = L.circleMarker([h.lat, h.lon], {
            radius: 5,
            color: isSevere ? '#BF4545' : '#C68A28',
            weight: 1,
            fillColor: isSevere ? '#BF4545' : '#C68A28',
            fillOpacity: 0.65,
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
            html: `<div style="background:#BF4545;color:#fff;border:2px solid #14232D;border-radius:4px;padding:1px 5px;font-size:10px;font-weight:700;white-space:nowrap;">! ${TraffiQ.escapeHtml(inc.severity)}</div>`,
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
      },
      drawRoute(geojsonGeometry, color = '#176B87', dashed = false, fit = true) {
        if (!geojsonGeometry || !geojsonGeometry.coordinates) return;
        const latlngs = geojsonGeometry.coordinates.map(c => [c[1], c[0]]);
        const line = L.polyline(latlngs, {
          color,
          weight: dashed ? 4 : 5,
          opacity: 0.9,
          dashArray: dashed ? '8 6' : null,
        }).addTo(routesGroup);
        if (fit && latlngs.length) {
          map.fitBounds(line.getBounds(), { padding: [30, 30] });
        }
        return line;
      },
      invalidateSize() {
        setTimeout(() => map.invalidateSize(), 120);
      },
    };
  }

  return { createMap };
})();
