import { useEffect, useRef } from "react";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type {
  DispatchExplanationItem,
  GeoPayload,
  IncidentMarker,
  UnitState,
  ZoneFrameState
} from "../types";

export type MapLayerMode = "demand" | "uncertainty" | "coverage";

interface ChennaiMapProps {
  geo: GeoPayload;
  zones: Record<string, ZoneFrameState>;
  units: UnitState[];
  incidents: IncidentMarker[];
  dispatches: DispatchExplanationItem[];
  layerMode: MapLayerMode;
  darkTheme: boolean;
  compact?: boolean;
  title?: string;
  onSelectDispatch: (d: DispatchExplanationItem) => void;
}

function buildBlankStyle(dark: boolean): maplibregl.StyleSpecification {
  return {
    version: 8,
    sources: {},
    layers: [
      {
        id: "background",
        type: "background",
        paint: {
          "background-color": dark ? "#0b1120" : "#f1f5f9"
        }
      }
    ]
  };
}

export function ChennaiMap({
  geo,
  zones,
  units,
  incidents,
  dispatches,
  layerMode,
  darkTheme,
  compact = false,
  title,
  onSelectDispatch
}: ChennaiMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const dispatchesRef = useRef<DispatchExplanationItem[]>(dispatches);
  dispatchesRef.current = dispatches;
  const latestDataRef = useRef({ zones, units, incidents, layerMode });
  latestDataRef.current = { zones, units, incidents, layerMode };

  function syncSources(map: maplibregl.Map) {
    if (!map.isStyleLoaded()) return;
    const {
      zones: curZones,
      units: curUnits,
      incidents: curIncidents,
      layerMode: curMode
    } = latestDataRef.current;

    const updatedZones: GeoJSON.FeatureCollection = {
      type: "FeatureCollection",
      features: geo.zones.features.map((f) => {
        const zid = String(f.properties?.zone_id ?? "");
        const st = curZones[zid];
        let fillColor = "#334155";
        let fillOpacity = 0.72;
        if (st) {
          if (curMode === "demand") {
            const v = Math.min(1, st.estimated_demand / 14);
            fillColor = v > 0.7 ? "#b91c1c" : v > 0.45 ? "#ea580c" : v > 0.2 ? "#eab308" : "#1e3a5f";
            fillOpacity = 0.5 + 0.38 * v;
          } else if (curMode === "uncertainty") {
            const w = Math.min(1, st.interval_width / 12);
            fillColor = "#7c3aed";
            fillOpacity = 0.22 + 0.65 * w;
          } else {
            const c = st.reporting_coverage_hat;
            fillColor = c < 0.5 ? "#dc2626" : c < 0.75 ? "#f59e0b" : "#0d9488";
            fillOpacity = 0.72;
          }
        }
        return {
          ...f,
          properties: {
            ...f.properties,
            fillColor,
            fillOpacity,
            corridor_closed: st?.corridor_closed ?? false
          }
        };
      })
    };

    const assignFeatures: GeoJSON.Feature[] = curUnits
      .filter((u) => u.active)
      .map((u) => ({
        type: "Feature",
        properties: { unit_id: u.unit_id, target_zone: u.target_zone },
        geometry: {
          type: "LineString",
          coordinates: [
            [u.from_lon, u.from_lat],
            [u.lon, u.lat]
          ]
        }
      }));

    const unitFeatures: GeoJSON.Feature[] = curUnits.map((u) => ({
      type: "Feature",
      properties: { unit_id: u.unit_id, active: u.active, target_zone: u.target_zone },
      geometry: { type: "Point", coordinates: [u.lon, u.lat] }
    }));

    const incFeatures: GeoJSON.Feature[] = curIncidents.map((inc) => ({
      type: "Feature",
      properties: { urgency: inc.urgency, zone_id: inc.zone_id },
      geometry: { type: "Point", coordinates: [inc.lon, inc.lat] }
    }));

    (map.getSource("zones") as maplibregl.GeoJSONSource | undefined)?.setData(updatedZones);
    (map.getSource("assignments") as maplibregl.GeoJSONSource | undefined)?.setData({
      type: "FeatureCollection",
      features: assignFeatures
    });
    (map.getSource("units") as maplibregl.GeoJSONSource | undefined)?.setData({
      type: "FeatureCollection",
      features: unitFeatures
    });
    (map.getSource("incidents") as maplibregl.GeoJSONSource | undefined)?.setData({
      type: "FeatureCollection",
      features: incFeatures
    });
  }

  useEffect(() => {
    if (!containerRef.current) return;
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: buildBlankStyle(darkTheme),
      center: [80.24, 13.05],
      zoom: compact ? 9.6 : 10.2,
      attributionControl: false
    });

    map.on("load", () => {
      map.addSource("zones", {
        type: "geojson",
        data: geo.zones
      });
      map.addSource("waterways", {
        type: "geojson",
        data: geo.waterways
      });
      map.addSource("depots", {
        type: "geojson",
        data: geo.depots
      });
      map.addSource("assignments", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] }
      });
      map.addSource("incidents", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] }
      });
      map.addSource("units", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] }
      });

      map.addLayer({
        id: "zones-fill",
        type: "fill",
        source: "zones",
        paint: {
          "fill-color": ["coalesce", ["get", "fillColor"], "#334155"],
          "fill-opacity": ["coalesce", ["get", "fillOpacity"], 0.72]
        }
      });

      map.addLayer({
        id: "zones-outline",
        type: "line",
        source: "zones",
        paint: {
          "line-color": [
            "case",
            ["==", ["get", "corridor_closed"], true],
            "#ef4444",
            darkTheme ? "#64748b" : "#475569"
          ],
          "line-width": ["case", ["==", ["get", "corridor_closed"], true], 2.8, 1.0]
        }
      });

      map.addLayer({
        id: "waterways-line",
        type: "line",
        source: "waterways",
        paint: {
          "line-color": "#38bdf8",
          "line-width": 1.3,
          "line-opacity": 0.75
        }
      });

      map.addLayer({
        id: "assignments-line",
        type: "line",
        source: "assignments",
        paint: {
          "line-color": "#f59e0b",
          "line-width": 2.4,
          "line-dasharray": [2, 1.5]
        }
      });

      map.addLayer({
        id: "incidents-circle",
        type: "circle",
        source: "incidents",
        paint: {
          "circle-radius": ["+", 3, ["*", ["get", "urgency"], 2]],
          "circle-color": [
            "match",
            ["get", "urgency"],
            3,
            "#ef4444",
            2,
            "#f97316",
            "#eab308"
          ],
          "circle-opacity": 0.75,
          "circle-stroke-width": 1,
          "circle-stroke-color": "#0f172a"
        }
      });

      map.addLayer({
        id: "depots-circle",
        type: "circle",
        source: "depots",
        paint: {
          "circle-radius": 5,
          "circle-color": "#ffffff",
          "circle-stroke-color": "#d97706",
          "circle-stroke-width": 2.5
        }
      });

      map.addLayer({
        id: "units-circle",
        type: "circle",
        source: "units",
        paint: {
          "circle-radius": ["case", ["==", ["get", "active"], true], 7, 5],
          "circle-color": ["case", ["==", ["get", "active"], true], "#10b981", "#94a3b8"],
          "circle-stroke-color": "#ffffff",
          "circle-stroke-width": 2
        }
      });

      map.on("click", "units-circle", (ev) => {
        const feat = ev.features?.[0];
        const uid = feat?.properties?.unit_id as string | undefined;
        if (!uid) return;
        const found = dispatchesRef.current.find((d) => d.unit_id === uid);
        if (found) onSelectDispatch(found);
      });

      map.on("click", "assignments-line", (ev) => {
        const feat = ev.features?.[0];
        const uid = feat?.properties?.unit_id as string | undefined;
        if (!uid) return;
        const found = dispatchesRef.current.find((d) => d.unit_id === uid);
        if (found) onSelectDispatch(found);
      });

      map.on("mouseenter", "units-circle", () => {
        map.getCanvas().style.cursor = "pointer";
      });
      map.on("mouseleave", "units-circle", () => {
        map.getCanvas().style.cursor = "";
      });
      syncSources(map);
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, [geo]);

  // Update theme background cleanly
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.isStyleLoaded()) return;
    map.setPaintProperty("background", "background-color", darkTheme ? "#0b1120" : "#f1f5f9");
  }, [darkTheme]);

  // Batch-update GeoJSON sources without re-creating the map
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    syncSources(map);
  }, [geo, zones, units, incidents, layerMode]);

  return (
    <div className="relative h-full w-full overflow-hidden rounded-xl border border-slate-800">
      {title && (
        <div className="absolute left-3 top-3 z-10 rounded-md bg-slate-900/85 px-2.5 py-1 text-xs font-semibold text-slate-100 backdrop-blur">
          {title}
        </div>
      )}
      <div ref={containerRef} className="h-full w-full" />
      <div className="pointer-events-none absolute bottom-2 left-2 z-10 flex flex-wrap gap-2 rounded-md bg-slate-950/80 px-2.5 py-1.5 text-[11px] text-slate-300">
        <span className="flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-emerald-500" /> Active Unit
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-amber-500 bg-white" />{" "}
          Depot
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-red-500" /> Closed Corridor
        </span>
        <span className="text-slate-400">Click unit/line to inspect decision</span>
      </div>
    </div>
  );
}
