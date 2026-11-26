import { useCallback, useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { ApiOfflineBanner } from "./components/common/StatusStates";
import { TopNav } from "./components/layout/TopNav";
import { AboutModel } from "./pages/AboutModel";
import { Analytics } from "./pages/Analytics";
import { DatasetExplorer } from "./pages/DatasetExplorer";
import { IndiaMap } from "./pages/IndiaMap";
import { ModelPerformance } from "./pages/ModelPerformance";
import { Overview } from "./pages/Overview";
import { Prediction } from "./pages/Prediction";
import { ApiOfflineError, weatherApi } from "./services/api";
import type {
  ActualVsPredictedResponse,
  DatasetInfoResponse,
  FeaturesSchemaResponse,
  HealthResponse,
  LocationItem,
  ModelsMetricsResponse,
} from "./types/weather";

export function AppShell() {
  const location = useLocation();
  const isMapHome = location.pathname === "/";

  const [selectedCity, setSelectedCity] = useState<string>("Delhi");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [locations, setLocations] = useState<LocationItem[]>([]);
  const [metrics, setMetrics] = useState<ModelsMetricsResponse | null>(null);
  const [dataset, setDataset] = useState<DatasetInfoResponse | null>(null);
  const [featuresSchema, setFeaturesSchema] =
    useState<FeaturesSchemaResponse | null>(null);
  const [avp, setAvp] = useState<ActualVsPredictedResponse | null>(null);

  const [loadingCore, setLoadingCore] = useState<boolean>(true);
  const [loadingAvp, setLoadingAvp] = useState<boolean>(false);
  const [coreError, setCoreError] = useState<string | null>(null);
  const [avpError, setAvpError] = useState<string | null>(null);
  const [isOffline, setIsOffline] = useState<boolean>(false);

  const loadCoreData = useCallback(async () => {
    setLoadingCore(true);
    setCoreError(null);
    try {
      const [healthRes, locRes, metricsRes, datasetRes, featRes] =
        await Promise.all([
          weatherApi.getHealth(),
          weatherApi.getLocations(),
          weatherApi.getModelsMetrics(),
          weatherApi.getDatasetInfo(),
          weatherApi.getModelsFeatures(),
        ]);
      setHealth(healthRes);
      setLocations(locRes.locations);
      setMetrics(metricsRes);
      setDataset(datasetRes);
      setFeaturesSchema(featRes);
      setIsOffline(false);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Failed to connect to RainCast API.";
      setCoreError(msg);
      if (err instanceof ApiOfflineError) {
        setIsOffline(true);
      }
    } finally {
      setLoadingCore(false);
    }
  }, []);

  const loadAvp = useCallback(async () => {
    setLoadingAvp(true);
    setAvpError(null);
    try {
      const res = await weatherApi.getActualVsPredicted(500);
      setAvp(res);
      setIsOffline(false);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Failed to load test predictions.";
      setAvpError(msg);
      if (err instanceof ApiOfflineError) {
        setIsOffline(true);
      }
    } finally {
      setLoadingAvp(false);
    }
  }, []);

  useEffect(() => {
    void loadCoreData();
    void loadAvp();
  }, [loadCoreData, loadAvp]);

  const handleRetryAll = () => {
    void loadCoreData();
    void loadAvp();
  };

  return (
    <div className="min-h-screen bg-[#07111F] text-[#F8FAFC]">
      <TopNav health={health} isOffline={isOffline} />

      <main className={isMapHome ? "w-full" : "mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8"}>
        {isOffline && (
          <div className={isMapHome ? "mx-auto max-w-7xl px-4 pt-4" : "mb-6"}>
            <ApiOfflineBanner
              message={
                coreError ??
                "The RainCast AI FastAPI backend is currently unreachable."
              }
              onRetry={handleRetryAll}
              retrying={loadingCore || loadingAvp}
            />
          </div>
        )}

        <Routes>
          <Route
            path="/"
            element={
              <Overview
                health={health}
                locations={locations}
                metrics={metrics}
                dataset={dataset}
                selectedCity={selectedCity}
                onSelectCity={setSelectedCity}
                loading={loadingCore}
                error={coreError}
                onRetry={handleRetryAll}
              />
            }
          />
          <Route
            path="/predict"
            element={
              <Prediction
                locations={locations}
                selectedCity={selectedCity}
                onSelectCity={setSelectedCity}
                onApiStatusChange={setIsOffline}
              />
            }
          />
          <Route
            path="/map"
            element={
              <IndiaMap
                locations={locations}
                selectedCity={selectedCity}
                onSelectCity={setSelectedCity}
                loading={loadingCore}
                error={coreError}
                onRetry={handleRetryAll}
              />
            }
          />
          <Route
            path="/analytics"
            element={
              <Analytics
                locations={locations}
                selectedCity={selectedCity}
                onSelectCity={setSelectedCity}
                metrics={metrics}
                dataset={dataset}
                avp={avp}
                loadingCore={loadingCore}
                loadingAvp={loadingAvp}
                errorCore={coreError}
                errorAvp={avpError}
                onRetry={handleRetryAll}
              />
            }
          />
          <Route
            path="/performance"
            element={
              <ModelPerformance
                metrics={metrics}
                loading={loadingCore}
                error={coreError}
                onRetry={handleRetryAll}
              />
            }
          />
          <Route
            path="/dataset"
            element={
              <DatasetExplorer
                dataset={dataset}
                selectedCity={selectedCity}
                onSelectCity={setSelectedCity}
                loading={loadingCore}
                error={coreError}
                onRetry={handleRetryAll}
              />
            }
          />
          <Route
            path="/about"
            element={
              <AboutModel
                featuresSchema={featuresSchema}
                metrics={metrics}
                loading={loadingCore}
                error={coreError}
                onRetry={handleRetryAll}
              />
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <AppShell />
    </BrowserRouter>
  );
}

export default App;
