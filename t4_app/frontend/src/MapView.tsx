import { useEffect, useMemo, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { MapboxOverlay } from "@deck.gl/mapbox";
import { ColumnLayer, GeoJsonLayer, ScatterplotLayer, SolidPolygonLayer } from "@deck.gl/layers";
import { api, type Gov, type Site } from "./api";
import type { Ctx, Lens } from "./lenses";
import { fmt } from "./theme";

export type Selection = { type: "gov" | "site" | "customer"; id: string; site?: string } | null;

type NetSite = {
  site_code: string; lat: number; lon: number; ville: string; technos: string; reach: number;
  sectors: [number, string, number][]; omni: [string, number][]; customers: number; inc_n_30d: number; inc_open: number;
  mean_qoe: number | null;
};

const HOME = { pitch: 30, bearing: 0 };
const TUNISIA: [[number, number], [number, number]] = [[7.5, 30.25], [11.6, 37.35]];
// basemaps: only tile coordinates leave the browser
export type Basemap = "light" | "streets" | "satellite";
const PLACE_NAME: any = ["coalesce", ["get", "name:latin"], ["get", "name_en"], ["get", "name"]];
const SATELLITE: maplibregl.StyleSpecification = {
  version: 8,
  glyphs: "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
  sources: {
    imagery: {
      type: "raster", tileSize: 256, maxzoom: 19,
      tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
      attribution: "Imagery © Esri, Maxar, Earthstar Geographics",
    },
    omt: { type: "vector", url: "https://tiles.openfreemap.org/planet" },
  },
  layers: [
    { id: "imagery", type: "raster", source: "imagery" },
    // sharp vector place names over the imagery
    {
      id: "towns", type: "symbol", source: "omt", "source-layer": "place", minzoom: 8,
      filter: ["match", ["get", "class"], ["town", "village", "suburb"], true, false],
      layout: { "text-field": PLACE_NAME, "text-font": ["Noto Sans Regular"], "text-size": 12 },
      paint: { "text-color": "#ffffff", "text-halo-color": "rgba(0,0,0,0.75)", "text-halo-width": 1.4 },
    },
    {
      id: "cities", type: "symbol", source: "omt", "source-layer": "place",
      filter: ["==", ["get", "class"], "city"],
      layout: { "text-field": PLACE_NAME, "text-font": ["Noto Sans Bold"], "text-size": 14 },
      paint: { "text-color": "#ffffff", "text-halo-color": "rgba(0,0,0,0.8)", "text-halo-width": 1.6 },
    },
  ],
};
const STYLES: Record<Basemap, string | maplibregl.StyleSpecification> = {
  light: "https://tiles.openfreemap.org/styles/positron",
  streets: "https://tiles.openfreemap.org/styles/liberty",
  satellite: SATELLITE,
};
const TOP_DOWN_FROM = 7.2; // zoom where pillars give way to the network view, and the camera looks straight down
const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const EASE = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const TECH_RGB: Record<string, [number, number, number]> = {
  "5G": [255, 121, 0], "4G": [40, 40, 40], "3G": [120, 120, 120], "2G": [170, 170, 170],
};
const TECH_ORDER = ["2G", "3G", "4G", "5G"]; // low bands (largest wedges) drawn first
const FLAT = { depthCompare: "always", depthWriteEnabled: false } as const; // 2D overlays never z-fight the ground fill

// re-tint the public basemap to the app palette; labels kept quiet
function tint(map: maplibregl.Map) {
  for (const l of map.getStyle().layers ?? []) {
    const id = l.id.toLowerCase();
    try {
      if (l.type === "background") map.setPaintProperty(l.id, "background-color", "#F2F2F2");
      else if (id.includes("water") && l.type === "fill") map.setPaintProperty(l.id, "fill-color", "#DFE5E9");
      else if ((id.includes("landuse") || id.includes("landcover") || id.includes("park")) && l.type === "fill")
        map.setPaintProperty(l.id, "fill-opacity", 0.25);
      else if (l.type === "line" && (id.includes("road") || id.includes("highway") || id.includes("street")))
        map.setPaintProperty(l.id, "line-opacity", 0.35);
      else if (l.type === "line" && id.includes("boundary")) map.setPaintProperty(l.id, "line-opacity", 0.0);
      else if (l.type === "symbol") {
        map.setPaintProperty(l.id, "text-color", "#595959");
        map.setPaintProperty(l.id, "text-halo-color", "#F2F2F2");
        if (!(id.includes("place") || id.includes("city") || id.includes("town")) || id.includes("country") || id.includes("continent"))
          map.setLayoutProperty(l.id, "visibility", "none");
        else map.setPaintProperty(l.id, "text-opacity", 0.75);
      }
    } catch { /* layer without that property */ }
  }
}

function bbox(feature: any): [[number, number], [number, number]] {
  let x0 = 180, y0 = 90, x1 = -180, y1 = -90;
  const walk = (c: any) => {
    if (typeof c[0] === "number") { x0 = Math.min(x0, c[0]); y0 = Math.min(y0, c[1]); x1 = Math.max(x1, c[0]); y1 = Math.max(y1, c[1]); }
    else c.forEach(walk);
  };
  walk(feature.geometry.coordinates);
  return [[x0, y0], [x1, y1]];
}

/** sector wedge: apex at the site, arc of +-32 deg around the azimuth (north = 0, clockwise) */
function wedge(lon: number, lat: number, az: number, r: number, half = 32): [number, number][] {
  const pts: [number, number][] = [[lon, lat]];
  const kLat = r / 111320, kLon = r / (111320 * Math.cos((lat * Math.PI) / 180));
  for (let a = az - half; a <= az + half + 0.01; a += 8) {
    const t = (a * Math.PI) / 180;
    pts.push([lon + Math.sin(t) * kLon, lat + Math.cos(t) * kLat]);
  }
  pts.push([lon, lat]);
  return pts;
}

type Props = {
  sites: Site[]; govs: Gov[]; geo: any; lens: Lens; ctx: Ctx; selection: Selection;
  onSelect: (s: Selection) => void; dataVersion: number; padding: { left: number; right: number; bottom: number };
};

export default function MapView({ sites, govs, geo, lens, ctx, selection, onSelect, dataVersion, padding }: Props) {
  const [basemap, setBasemap] = useState<Basemap>(() => (localStorage.getItem("cxp-basemap") as Basemap) || "light");
  const basemapRef = useRef<Basemap>(basemap);
  const activeGovRef = useRef<string | undefined>(undefined);
  const el = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const overlay = useRef<MapboxOverlay | null>(null);
  const marker = useRef<maplibregl.Marker | null>(null);
  const zoomRef = useRef(5.4);
  const frame = useRef(0);
  const netStart = useRef(0);
  const [ready, setReady] = useState(false);
  const [grown, setGrown] = useState(false);
  const [net, setNet] = useState<{ gov: string; sites: NetSite[] } | null>(null);

  const govByName = useMemo(() => Object.fromEntries(govs.map((g) => [g.gov, g])), [govs]);
  const siteByCode = useMemo(() => Object.fromEntries(sites.map((s) => [s.site_code, s])), [sites]);
  const scale = useMemo(() => {
    const v = sites.map(lens.elev).filter((x) => x > 0).sort((a, b) => a - b);
    return 34000 / (v[Math.floor(v.length * 0.95)] || 1);
  }, [sites, lens]);
  const focusCode = selection?.type === "site" ? selection.id : selection?.type === "customer" ? selection.site : undefined;
  const focus = focusCode ? siteByCode[focusCode] : undefined;
  const activeGov = selection?.type === "gov" ? selection.id : focus?.gov;
  activeGovRef.current = activeGov;
  const sel = selection?.type === "gov" ? selection.id : undefined;

  // ---------------------------------------------------------------- network layer of the active governorate
  useEffect(() => {
    if (!activeGov) { setNet(null); return; }
    if (net?.gov === activeGov) return;
    let live = true;
    api.network(activeGov)
      .then((d) => { if (live) { netStart.current = performance.now(); setNet({ gov: activeGov, sites: d.sites }); } })
      .catch(() => {});
    return () => { live = false; };
  }, [activeGov]);

  const sectorPolys = useMemo(() => {
    if (!net) return [];
    const out: { polygon: [number, number][]; tech: string; site: string }[] = [];
    for (const s of net.sites) {
      const secs = [...s.sectors].sort((a, b) => TECH_ORDER.indexOf(a[1]) - TECH_ORDER.indexOf(b[1]));
      for (const [az, tech, r] of secs) out.push({ polygon: wedge(s.lon, s.lat, az, r), tech, site: s.site_code });
    }
    return out;
  }, [net]);

  // ---------------------------------------------------------------- expensive layers: rebuilt only when data / lens / selection change
  const base = useMemo(() => {
    if (!sites.length || !geo) return null;
    const dur = reduced() ? 0 : 900;
    const govLayer = new GeoJsonLayer({
      id: "govs", data: geo, pickable: true, stroked: true, filled: true,
      getFillColor: (f: any) => {
        const g = govByName[f.properties.gov];
        const c = g ? lens.govFill(g, ctx) : [224, 224, 224];
        return [c[0], c[1], c[2], sel && sel !== f.properties.gov ? 26 : 64];
      },
      getLineColor: (f: any) => (f.properties.gov === sel ? [0, 0, 0, 255] : [255, 255, 255, 230]),
      getLineWidth: (f: any) => (f.properties.gov === sel ? 2.5 : 1),
      lineWidthUnits: "pixels",
      updateTriggers: { getFillColor: [lens.id, sel, dataVersion], getLineColor: sel, getLineWidth: sel },
      transitions: { getFillColor: { duration: dur, easing: EASE } },
      onClick: (i: any) => i.object && onSelect({ type: "gov", id: i.object.properties.gov }),
    });
    const columns = new ColumnLayer<Site>({
      id: "sites", data: sites, diskResolution: 6, radius: 1000, extruded: true, pickable: true, autoHighlight: true,
      highlightColor: [0, 0, 0, 200],
      getPosition: (s) => [s.lon, s.lat],
      getElevation: (s) => (grown ? Math.min(lens.elev(s) * scale, 110000) : 0),
      getFillColor: (s) => {
        const c = lens.fill(s, ctx);
        return [c[0], c[1], c[2], sel && s.gov !== sel ? 70 : 235];
      },
      material: { ambient: 0.55, diffuse: 0.55, shininess: 24, specularColor: [255, 255, 255] },
      updateTriggers: { getElevation: [lens.id, scale, dataVersion, grown], getFillColor: [lens.id, sel, dataVersion] },
      transitions: {
        getElevation: { duration: reduced() ? 0 : 700, easing: EASE },
        getFillColor: { duration: dur, easing: EASE },
      },
      onClick: (i: any) => i.object && onSelect({ type: "site", id: i.object.site_code }),
    });
    return { govLayer, columns };
  }, [sites, geo, lens, ctx, sel, scale, govByName, dataVersion, grown]);

  // what the lens measures, per site, for the bubbles and labels of the governorate view
  const kpi = (s: Site) =>
    lens.id === "churn" ? s.expected_churners : lens.id === "contact" ? s.contacts_recent
      : lens.id === "experience" ? s.poor_qoe : s.inc_minutes_30d;
  const KPI_UNIT: Record<string, string> = {
    churn: "expected churners", contact: "contacts since Sep", experience: "with poor voice QoE", network: "min down, 30 d",
  };

  const netLayers = useMemo(() => {
    if (!net) return null;
    const dur = reduced() ? 0 : 700;
    const sectors = new SolidPolygonLayer({
      id: "sectors", data: sectorPolys, getPolygon: (d: any) => d.polygon, filled: true, extruded: false,
      getFillColor: (d: any) => [...(TECH_RGB[d.tech] ?? [150, 150, 150]), d.tech === "5G" ? 70 : 34] as any,
      pickable: false, parameters: FLAT as any,
    });
    const focusSectors = focusCode ? new SolidPolygonLayer({
      id: "focus-sectors", data: sectorPolys.filter((d: any) => d.site === focusCode), getPolygon: (d: any) => d.polygon,
      getFillColor: [255, 121, 0, 120], pickable: false, parameters: FLAT as any,
    }) : null;
    const wave = (id: string) => new ScatterplotLayer<NetSite>({
      id, data: net.sites, getPosition: (s) => [s.lon, s.lat], getRadius: (s) => s.reach, radiusUnits: "meters",
      stroked: true, filled: false, lineWidthUnits: "pixels", getLineWidth: 1.5,
      getLineColor: (s) => (s.inc_n_30d ? [134, 98, 196, 255] : [255, 121, 0, 255]), pickable: false,
      parameters: FLAT as any,
    });
    // KPI bubbles replace the pillars: size and colour = the active lens, purple ring = incident in 30 days
    const vals = net.sites.map((n) => (siteByCode[n.site_code] ? kpi(siteByCode[n.site_code]) : 0));
    const vmax = Math.max(1e-6, ...vals);
    const bubbles = new ScatterplotLayer<NetSite>({
      id: "bts", data: net.sites, getPosition: (s) => [s.lon, s.lat], radiusUnits: "pixels",
      getRadius: (s) => {
        const m = siteByCode[s.site_code];
        return m ? 4 + 15 * Math.sqrt(Math.max(0, kpi(m)) / vmax) : 3;
      },
      getFillColor: (s) => {
        const m = siteByCode[s.site_code];
        if (!m) return [60, 60, 60, 220];
        const c = lens.fill(m, ctx);
        return [c[0], c[1], c[2], 215];
      },
      stroked: true, lineWidthUnits: "pixels",
      getLineWidth: (s) => (s.inc_n_30d ? 3 : 1.5),
      getLineColor: (s) => (s.site_code === focusCode ? [0, 0, 0, 255] : s.inc_n_30d ? [134, 98, 196, 255] : [255, 255, 255, 255]),
      pickable: true, autoHighlight: true, highlightColor: [0, 0, 0, 90], parameters: FLAT as any,
      updateTriggers: { getRadius: [lens.id, dataVersion], getFillColor: [lens.id, dataVersion], getLineColor: focusCode, getLineWidth: focusCode },
      transitions: { getRadius: { duration: dur, easing: EASE }, getFillColor: { duration: dur, easing: EASE } },
      onClick: (i: any) => i.object && onSelect({ type: "site", id: i.object.site_code }),
    });
    return { sectors, focusSectors, bubbles, waves: [wave("wave-a"), wave("wave-b"), wave("wave-c")] };
  }, [net, sectorPolys, lens, ctx, siteByCode, focusCode, dataVersion]);

  // ---------------------------------------------------------------- imperative render: only cheap uniform props change per frame
  const draw = useRef<() => void>(() => {});
  draw.current = () => {
    const ov = overlay.current;
    if (!ov || !base) return;
    const z = zoomRef.current;
    const mpp = (156543 * 0.83) / 2 ** z;
    const netOn = !!netLayers && z > 7.2;
    const radius = Math.min(5200, Math.max(160, mpp * 1.8));
    const elevationScale = Math.min(1, Math.pow(2, (6.1 - z) * 0.9));
    const t = performance.now();
    // the governorate tint fades as you zoom in, so streets and sectors stay readable
    const baseTint = basemapRef.current === "light" ? 1 : 0.55;
    const layers: any[] = [base.govLayer.clone({ opacity: baseTint * (z > 7.5 ? Math.max(0.22, 1 - (z - 7.5) * 0.3) : 1) })];
    if (netOn && netLayers) {
      const k = reduced() ? 1 : EASE(Math.min(1, (t - netStart.current) / 900));
      layers.push(netLayers.sectors.clone({ opacity: 0.9 * k }));
      if (netLayers.focusSectors) layers.push(netLayers.focusSectors);
      // three staggered rings sweep out to each site's reach and fade, continuously
      netLayers.waves.forEach((w, i) => {
        const ph = reduced() ? 1 : (t / 3000 + i / 3) % 1;
        layers.push(w.clone({ radiusScale: Math.max(0.02, ph * k), opacity: reduced() ? 0.25 : 0.7 * (1 - ph) * k }));
      });
      layers.push(netLayers.bubbles.clone({ opacity: k }));
      // pillars fade out when you enter a governorate: bubbles carry the KPI instead
      const fadeCols = reduced() ? 0 : Math.max(0, 1 - (t - netStart.current) / 450);
      if (fadeCols > 0) layers.push(base.columns.clone({ radius, elevationScale, opacity: fadeCols }));
    } else {
      layers.push(base.columns.clone({ radius, elevationScale }));
    }
    ov.setProps({
      layers,
      getTooltip: ({ object, layer }: any) => {
        if (!object) return null;
        if (layer?.id === "bts") {
          const s = object as NetSite;
          const m = siteByCode[s.site_code];
          return { className: "map-tip", html: `<strong>${s.site_code}</strong><span>${s.ville ?? ""} · ${s.technos ?? ""}</span>
            <dl>${m ? `<dt>${lens.height}</dt><dd>${fmt.one(kpi(m))}</dd>` : ""}
            <dt>Customers</dt><dd>${fmt.int(s.customers)}</dd><dt>Sectors</dt><dd>${s.sectors.length}</dd>
            <dt>Indicative reach</dt><dd>${(s.reach / 1000).toFixed(1)} km</dd><dt>Incidents, 30 d</dt><dd>${fmt.int(s.inc_n_30d)}</dd></dl>` };
        }
        if (object.site_code) {
          const s = object as Site;
          return { className: "map-tip", html: `<strong>${s.site_code}</strong><span>${s.ville ?? ""}, ${s.gov ?? ""}</span>
            <dl><dt>${lens.height}</dt><dd>${fmt.one(lens.id === "network" ? s.inc_minutes_30d : lens.elev(s))}</dd>
            <dt>Customers</dt><dd>${fmt.int(s.customers)}</dd></dl>` };
        }
        const g = govByName[object.properties?.gov];
        return g ? { className: "map-tip", html: `<strong>${g.gov}</strong><span>${lens.govLabel(g)}</span>` } : null;
      },
    });
  };

  // redraw on data changes; while a governorate is open, the waves animate continuously at ~30 fps
  useEffect(() => {
    cancelAnimationFrame(frame.current);
    draw.current();
    if (!netLayers || reduced()) return;
    let last = 0;
    const tick = (now: number) => {
      if (now - last >= 33) { last = now; draw.current(); }
      frame.current = requestAnimationFrame(tick);
    };
    frame.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame.current);
  }, [base, netLayers]);

  // ---------------------------------------------------------------- map init (once)
  useEffect(() => {
    if (!el.current) return;
    const m = new maplibregl.Map({
      container: el.current, style: STYLES[basemapRef.current] as any, center: [9.55, 33.85], zoom: 5.4, pitch: 0, bearing: 0,
      attributionControl: { compact: true }, maxPitch: 70,
    });
    m.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");
    const ov = new MapboxOverlay({ interleaved: false, layers: [] });
    m.addControl(ov as any);
    let pending = false;
    m.on("zoom", () => {
      zoomRef.current = m.getZoom();
      if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; draw.current(); }); }
    });
    m.on("style.load", () => { if (basemapRef.current === "light") tint(m); });
    // viewing angle follows the view: tilted for the pillars, straight down for the network view
    m.on("zoomend", () => {
      if (m.isMoving()) return;
      const target = activeGovRef.current && m.getZoom() > TOP_DOWN_FROM ? 0 : HOME.pitch;
      if (Math.abs(m.getPitch() - target) > 3) m.easeTo({ pitch: target, duration: reduced() ? 0 : 650, easing: EASE });
    });
    m.once("style.load", () => {
      const cam = m.cameraForBounds(TUNISIA, { padding: { top: 84, left: 372, right: 36, bottom: 76 }, ...HOME });
      m.easeTo({ ...(cam ?? {}), ...HOME, duration: reduced() ? 0 : 2400, easing: EASE });
      setReady(true);
    });
    map.current = m;
    overlay.current = ov;
    (window as any).__cxmap = m;
    return () => { cancelAnimationFrame(frame.current); m.remove(); };
  }, []);

  // the columns grow in once, while the camera tilts into 3D
  useEffect(() => {
    if (!sites.length || grown) return;
    const t = setTimeout(() => setGrown(true), 350);
    return () => clearTimeout(t);
  }, [sites.length, grown]);

  // basemap switch (the deck.gl overlay is independent of the style and survives the swap)
  useEffect(() => {
    basemapRef.current = basemap;
    localStorage.setItem("cxp-basemap", basemap);
    const m = map.current;
    if (m && ready) m.setStyle(STYLES[basemap] as any);
  }, [basemap]);

  // readable HTML labels for the 5 sites that weigh most on the lens (crisp text, real font, follow the map)
  const labelMarkers = useRef<maplibregl.Marker[]>([]);
  useEffect(() => {
    const m = map.current;
    labelMarkers.current.forEach((x) => x.remove());
    labelMarkers.current = [];
    if (!m || !net) return;
    const top = net.sites.filter((n) => siteByCode[n.site_code] && kpi(siteByCode[n.site_code]) > 0)
      .sort((a, b) => kpi(siteByCode[b.site_code]) - kpi(siteByCode[a.site_code])).slice(0, 5);
    top.forEach((n, i) => {
      // the marker element is positioned by MapLibre (transform); the entrance animation lives on an inner element
      const d = document.createElement("button");
      d.className = "kpi-label-anchor";
      d.innerHTML = `<span class="kpi-label" style="animation-delay:${300 + i * 90}ms"><strong>${n.site_code}</strong><span>${fmt.one(kpi(siteByCode[n.site_code]))} ${KPI_UNIT[lens.id]}</span></span>`;
      d.onclick = (e) => { e.stopPropagation(); onSelect({ type: "site", id: n.site_code }); };
      labelMarkers.current.push(new maplibregl.Marker({ element: d, anchor: "left", offset: [16, 0] }).setLngLat([n.lon, n.lat]).addTo(m));
    });
  }, [net, lens, siteByCode, dataVersion]);

  // pulsing focus marker: CSS animation, no per-frame WebGL work
  useEffect(() => {
    const m = map.current;
    marker.current?.remove();
    marker.current = null;
    if (!m || !focus) return;
    const d = document.createElement("div");
    d.className = "focus-pulse";
    marker.current = new maplibregl.Marker({ element: d }).setLngLat([focus.lon, focus.lat]).addTo(m);
  }, [focus?.site_code]);

  // ---------------------------------------------------------------- camera follows the selection
  useEffect(() => {
    const m = map.current;
    if (!m || !ready) return;
    // keep at least ~40% of the viewport free so cameraForBounds always has room
    const W = el.current?.clientWidth ?? window.innerWidth, H = el.current?.clientHeight ?? window.innerHeight;
    const sx = Math.min(1, (W * 0.6) / (padding.left + padding.right + 48));
    const sy = Math.min(1, (H * 0.6) / (padding.bottom + 114));
    const pad = { top: 90 * sy, left: (padding.left + 24) * sx, right: (padding.right + 24) * sx, bottom: (padding.bottom + 24) * sy };
    const dur = reduced() ? 0 : 1800;
    m.stop();
    if (!selection) {
      const cam = m.cameraForBounds(TUNISIA, { padding: { top: 84, left: 372, right: 36, bottom: Math.max(76, padding.bottom) }, ...HOME });
      m.flyTo({ ...(cam ?? {}), ...HOME, duration: dur, easing: EASE, essential: true });
      return;
    }
    if (selection.type === "gov" && geo) {
      const f = geo.features.find((x: any) => x.properties.gov === selection.id);
      if (f) {
        const b = bbox(f);
        const cam = m.cameraForBounds(b, { padding: pad, pitch: 0, bearing: 0 });
        const center: [number, number] = [(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2];
        m.flyTo({ center, zoom: 8.2, ...(cam ?? {}), pitch: 0, bearing: 0, duration: dur, easing: EASE, essential: true });
      }
    } else if (focus) {
      m.flyTo({ center: [focus.lon, focus.lat], zoom: 12.6, pitch: 0, bearing: 0, duration: dur * 1.1, easing: EASE, padding: pad, essential: true });
    }
  }, [selection?.type, selection?.id, focus?.site_code, geo, ready]);

  return (
    <>
      <div ref={el} className="map" role="application" aria-label="Map of sites and governorates" />
      <div className="basemap-switch" role="group" aria-label="Basemap">
        {([["light", "Map"], ["streets", "Streets"], ["satellite", "Satellite"]] as [Basemap, string][]).map(([k, l]) => (
          <button key={k} className={basemap === k ? "on" : ""} aria-pressed={basemap === k} onClick={() => { setBasemap(k); setTimeout(() => draw.current(), 50); }}>{l}</button>
        ))}
      </div>
      {net && (
        <div className="net-legend" aria-label="Network layer legend">
          <strong>{net.gov}: {net.sites.length} base stations</strong>
          <p className="net-kpi"><span className="bubble" aria-hidden />Bubble size: {lens.height.charAt(0).toLowerCase() + lens.height.slice(1)}. Colour: {lens.color.charAt(0).toLowerCase() + lens.color.slice(1)}.</p>
          <ul>
            {TECH_ORDER.slice().reverse().map((t) => (
              <li key={t}><span className="swatch" style={{ background: `rgb(${TECH_RGB[t].join(",")})` }} />{t} sectors</li>
            ))}
            <li><span className="ring" aria-hidden />Indicative reach</li>
            <li><span className="dot-inc" aria-hidden />Incident in 30 days</li>
          </ul>
        </div>
      )}
    </>
  );
}
