import "leaflet/dist/leaflet.css";
import { Compass, Layers, Minus, Plus } from "lucide-react";
import { useEffect, useState } from "react";
import {
  CircleMarker,
  MapContainer,
  Popup,
  TileLayer,
  Tooltip,
  useMap,
} from "react-leaflet";
import type { LocationItem } from "../../types/weather";

export type MapLayerMode = "street" | "satellite" | "night";

const INDIA_CENTER: [number, number] = [22.2, 79.2];
const INDIA_ZOOM = 5;

const LAYER_CONFIG: Record<
  MapLayerMode,
  { label: string; url: string; attribution: string; className?: string }
> = {
  street: {
    label: "Map",
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    attribution:
      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  },
  satellite: {
    label: "Satellite",
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{x}/{y}",
    attribution:
      "Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
  },
  night: {
    label: "Night",
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    attribution:
      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    className: "raincast-night-tiles",
  },
};

function MapController({
  selectedLocation,
  focusOnSelect,
  recenterSignal,
}: {
  selectedLocation: LocationItem | null;
  focusOnSelect: boolean;
  recenterSignal: number;
}) {
  const map = useMap();

  useEffect(() => {
    if (focusOnSelect && selectedLocation) {
      map.flyTo([selectedLocation.latitude, selectedLocation.longitude], 7, {
        duration: 0.9,
      });
    }
  }, [selectedLocation, focusOnSelect, map]);

  useEffect(() => {
    if (recenterSignal > 0) {
      map.flyTo(INDIA_CENTER, INDIA_ZOOM, { duration: 0.7 });
    }
  }, [recenterSignal, map]);

  return null;
}

function CustomZoomControls({ onRecenter }: { onRecenter: () => void }) {
  const map = useMap();
  return (
    <div className="absolute bottom-5 right-4 z-[450] flex flex-col gap-1.5">
      <button
        type="button"
        onClick={onRecenter}
        title="Reset India view"
        className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/15 bg-[#0B1728]/90 text-slate-200 shadow-lg backdrop-blur-md transition hover:border-[#22D3EE]/50 hover:text-[#22D3EE]"
      >
        <Compass className="h-4 w-4" />
      </button>
      <div className="flex flex-col overflow-hidden rounded-xl border border-white/15 bg-[#0B1728]/90 shadow-lg backdrop-blur-md">
        <button
          type="button"
          onClick={() => map.zoomIn()}
          title="Zoom in"
          className="flex h-9 w-9 items-center justify-center border-b border-white/10 text-slate-200 transition hover:bg-white/10 hover:text-white"
        >
          <Plus className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => map.zoomOut()}
          title="Zoom out"
          className="flex h-9 w-9 items-center justify-center text-slate-200 transition hover:bg-white/10 hover:text-white"
        >
          <Minus className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}

export function IndiaLeafletMap({
  locations,
  selectedCity,
  onSelectCity,
  onInspectCity,
  focusOnSelect = true,
  defaultLayer = "street",
  heightClass = "h-96",
  showControls = true,
  showAllSupported = false,
  bottomLeftOffsetClass = "bottom-5 left-4",
}: {
  locations: LocationItem[];
  selectedCity: string;
  onSelectCity: (city: string) => void;
  onInspectCity?: (city: string) => void;
  focusOnSelect?: boolean;
  defaultLayer?: MapLayerMode;
  heightClass?: string;
  showControls?: boolean;
  showAllSupported?: boolean;
  bottomLeftOffsetClass?: string;
}) {
  const [layer, setLayer] = useState<MapLayerMode>(defaultLayer);
  const [recenterSignal, setRecenterSignal] = useState(0);

  const visibleCities = showAllSupported
    ? locations
    : locations.filter((loc) => loc.has_parquet_data || loc.name === selectedCity);
  const selectedLocation =
    visibleCities.find((loc) => loc.name === selectedCity) ?? null;
  const activeTile = LAYER_CONFIG[layer];

  return (
    <div
      className={`relative overflow-hidden ${heightClass} ${
        layer === "night" ? "raincast-map-night" : ""
      }`}
    >
      <MapContainer
        center={INDIA_CENTER}
        zoom={INDIA_ZOOM}
        minZoom={4}
        maxZoom={11}
        zoomControl={false}
        scrollWheelZoom
        className="h-full w-full"
      >
        <TileLayer
          key={layer}
          attribution={activeTile.attribution}
          url={activeTile.url}
        />

        <MapController
          selectedLocation={selectedLocation}
          focusOnSelect={focusOnSelect}
          recenterSignal={recenterSignal}
        />

        {showControls && (
          <CustomZoomControls
            onRecenter={() => setRecenterSignal((prev) => prev + 1)}
          />
        )}

        {visibleCities.map((loc) => {
          const isSelected = loc.name === selectedCity;
          const pinColor = isSelected
            ? "#F43F5E"
            : loc.is_trained_city
              ? "#0284C7"
              : loc.has_parquet_data
                ? "#0EA5E9"
                : "#64748B";
          const fillColor = isSelected
            ? "#FB7185"
            : loc.is_trained_city
              ? "#22D3EE"
              : loc.has_parquet_data
                ? "#38BDF8"
                : "#94A3B8";

          return (
            <CircleMarker
              key={loc.name}
              center={[loc.latitude, loc.longitude]}
              radius={isSelected ? 12 : loc.is_trained_city ? 8 : loc.has_parquet_data ? 6 : 4.5}
              pathOptions={{
                color: "#FFFFFF",
                weight: isSelected ? 3 : 2,
                fillColor: layer === "street" ? pinColor : fillColor,
                fillOpacity: isSelected ? 1 : 0.9,
              }}
              eventHandlers={{
                click: () => onSelectCity(loc.name),
              }}
            >
              <Tooltip
                direction="top"
                offset={[0, -8]}
                permanent={isSelected}
                className="raincast-map-tooltip"
              >
                <span className="font-semibold">{loc.name}</span>
                {loc.is_trained_city && (
                  <span className="ml-1 text-[10px] text-cyan-300">★</span>
                )}
              </Tooltip>

              <Popup>
                <div className="min-w-[195px] space-y-1.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-bold text-white">
                      {loc.name}
                    </span>
                    <span className="rounded-full bg-cyan-500/20 px-2 py-0.5 text-[10px] font-semibold text-cyan-300">
                      {loc.is_trained_city ? "Trained Model" : "Parquet Ready"}
                    </span>
                  </div>
                  <div className="text-slate-300">
                    {loc.region} India • {loc.latitude.toFixed(2)}°N,{" "}
                    {loc.longitude.toFixed(2)}°E
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">
                    {loc.has_parquet_data && loc.rows
                      ? `${loc.rows.toLocaleString()} ERA5 days (${loc.min_date?.slice(0, 4)}–${loc.max_date?.slice(0, 4)})`
                      : "Live 16-day forecast & next-day ML ready"}
                  </div>
                  {onInspectCity && (
                    <button
                      type="button"
                      onClick={() => onInspectCity(loc.name)}
                      className="mt-1.5 w-full rounded-lg bg-[#22D3EE] px-2.5 py-1.5 text-[11px] font-semibold text-[#07111F] transition hover:brightness-110"
                    >
                      Predict Rainfall for {loc.name}
                    </button>
                  )}
                </div>
              </Popup>
            </CircleMarker>
          );
        })}
      </MapContainer>

      {showControls && (
        <div
          className={`absolute ${bottomLeftOffsetClass} z-[450] flex items-center gap-1.5 rounded-2xl border border-white/15 bg-[#0B1728]/90 p-1.5 shadow-xl backdrop-blur-md`}
        >
          <span className="flex items-center gap-1 px-2 text-[11px] font-medium text-slate-400">
            <Layers className="h-3.5 w-3.5 text-[#22D3EE]" />
          </span>
          {(["street", "satellite", "night"] as MapLayerMode[]).map((mode) => (
            <button
              key={mode}
              type="button"
              onClick={() => setLayer(mode)}
              className={`rounded-xl px-2.5 py-1 text-[11px] font-semibold transition ${
                layer === mode
                  ? "bg-[#22D3EE] text-[#07111F] shadow"
                  : "text-slate-300 hover:bg-white/10 hover:text-white"
              }`}
            >
              {LAYER_CONFIG[mode].label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
