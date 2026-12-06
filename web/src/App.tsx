import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  Columns2,
  HelpCircle,
  Moon,
  Pause,
  Play,
  ShieldCheck,
  Sparkles,
  Sun,
  Zap
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { ChennaiMap, type MapLayerMode } from "./components/ChennaiMap";
import { ExplainabilityDrawer } from "./components/ExplainabilityDrawer";
import { FairnessAuditPage } from "./components/FairnessAuditPage";
import { MetricsPanel } from "./components/MetricsPanel";
import { ResultsPage } from "./components/ResultsPage";
import type { DispatchExplanationItem, GeoPayload, SimulationPayload } from "./types";

type ActiveTab = "live" | "audit" | "results";

export default function App() {
  const [tab, setTab] = useState<ActiveTab>("live");
  const [geo, setGeo] = useState<GeoPayload | null>(null);
  const [sim, setSim] = useState<SimulationPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Scenario controls
  const [scenario, setScenario] = useState("strong_spatial_skew");
  const [seed, setSeed] = useState(42);
  const [fleetSize, setFleetSize] = useState(16);
  const [reportLoss, setReportLoss] = useState(0.35);
  const [spatialSkew, setSpatialSkew] = useState(1.25);
  const [injectSurge, setInjectSurge] = useState(false);
  const [injectClosure, setInjectClosure] = useState(false);
  const [compareMode, setCompareMode] = useState(true);
  const [layerMode, setLayerMode] = useState<MapLayerMode>("demand");
  const [darkTheme, setDarkTheme] = useState(true);

  // Playback state
  const [epochIdx, setEpochIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [demoMode, setDemoMode] = useState(false);
  const [selectedDispatch, setSelectedDispatch] = useState<DispatchExplanationItem | null>(null);
  const [showHelp, setShowHelp] = useState(true);

  useEffect(() => {
    fetch("/api/geo")
      .then((r) => r.json())
      .then((g: GeoPayload) => {
        setGeo(g);
        return runSimulation(false);
      })
      .catch((e) => {
        setError(`Failed to connect to FloodOpt API: ${String(e)}`);
        setLoading(false);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function runSimulation(isDemo: boolean) {
    setLoading(true);
    setError(null);
    setPlaying(false);
    setDemoMode(isDemo);
    try {
      const resp = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario,
          seed,
          fleet_size: fleetSize,
          report_loss_rate: reportLoss,
          loss_spatial_skew: spatialSkew,
          inject_surge: injectSurge,
          inject_closure: injectClosure,
          method_left: "greedy",
          method_right: "proposed",
          demo_mode: isDemo
        })
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const payload = (await resp.json()) as SimulationPayload;
      setSim(payload);
      setEpochIdx(0);
      if (isDemo) {
        setCompareMode(true);
        setPlaying(true);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (!playing || !sim) return;
    const intervalMs = demoMode ? 2200 / speed : 900 / speed;
    const id = window.setInterval(() => {
      setEpochIdx((prev) => {
        if (prev + 1 >= sim.frames.length) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [playing, speed, sim, demoMode]);

  const currentFrame = sim?.frames[epochIdx] ?? null;

  const diffChartData = useMemo(() => {
    if (!sim) return [];
    return sim.frames.slice(0, epochIdx + 1).map((f) => ({
      time_min: f.time_min,
      greedy_unmet: Number((f.left.metrics.unmet_fraction * 100).toFixed(1)),
      proposed_unmet: Number((f.right.metrics.unmet_fraction * 100).toFixed(1)),
      greedy_gap: Number((f.left.metrics.max_min_gap * 100).toFixed(1)),
      proposed_gap: Number((f.right.metrics.max_min_gap * 100).toFixed(1))
    }));
  }, [sim, epochIdx]);

  return (
    <div className="flex min-h-screen flex-col bg-slate-950 text-slate-100">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/90 px-4 py-2.5">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/20 text-emerald-400">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-bold tracking-tight text-white">
                FloodOpt — Chennai Flood Response Decision Support
              </h1>
              <span className="rounded-full border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-bold tracking-wide text-amber-300">
                SYNTHETIC DATA
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Research prototype • Event-time streaming + Bias-corrected Bayes/Conformal + CVaR Fair MILP
            </p>
          </div>
        </div>

        <nav className="flex items-center gap-1.5">
          <button
            onClick={() => setTab("live")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
              tab === "live"
                ? "bg-emerald-600 text-white"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            <Activity className="h-3.5 w-3.5" /> Live Operations
          </button>
          <button
            onClick={() => setTab("audit")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
              tab === "audit"
                ? "bg-emerald-600 text-white"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" /> Fairness Audit
          </button>
          <button
            onClick={() => setTab("results")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
              tab === "results"
                ? "bg-emerald-600 text-white"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5" /> Research Results
          </button>
          <button
            onClick={() => setShowHelp(true)}
            className="ml-2 rounded-lg bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700"
            title="How to read this dashboard"
          >
            <HelpCircle className="h-4 w-4" />
          </button>
        </nav>
      </header>

      {error && (
        <div className="m-4 rounded-lg border border-rose-500/40 bg-rose-950/40 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {tab === "audit" && <FairnessAuditPage />}
      {tab === "results" && <ResultsPage />}

      {tab === "live" && (
        <div className="flex flex-1 flex-col">
          <div className="grid flex-1 grid-cols-1 gap-3 p-3 lg:grid-cols-12">
            {/* Left Panel: Scenario Controls */}
            <aside className="flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3 lg:col-span-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  Scenario Control
                </span>
                <button
                  onClick={() => runSimulation(true)}
                  className="flex items-center gap-1 rounded-md bg-indigo-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-indigo-500"
                >
                  <Sparkles className="h-3 w-3" /> 1-Click Demo
                </button>
              </div>

              <label className="block text-xs">
                <span className="text-slate-400">Stress Scenario</span>
                <select
                  value={scenario}
                  onChange={(e) => setScenario(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                >
                  {geo?.scenarios.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </label>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <label>
                  <span className="text-slate-400">Seed</span>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(Number(e.target.value))}
                    className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs"
                  />
                </label>
                <label>
                  <span className="text-slate-400">Fleet Size ({fleetSize})</span>
                  <input
                    type="range"
                    min={6}
                    max={24}
                    value={fleetSize}
                    onChange={(e) => setFleetSize(Number(e.target.value))}
                    className="mt-2 w-full accent-emerald-500"
                  />
                </label>
              </div>

              <label className="block text-xs">
                <span className="text-slate-400">
                  Report Loss Rate ({Math.round(reportLoss * 100)}%)
                </span>
                <input
                  type="range"
                  min={0}
                  max={0.75}
                  step={0.05}
                  value={reportLoss}
                  onChange={(e) => setReportLoss(Number(e.target.value))}
                  className="mt-1 w-full accent-amber-500"
                />
              </label>

              <label className="block text-xs">
                <span className="text-slate-400">
                  Connectivity Spatial Skew ({spatialSkew.toFixed(2)})
                </span>
                <input
                  type="range"
                  min={0}
                  max={1.6}
                  step={0.1}
                  value={spatialSkew}
                  onChange={(e) => setSpatialSkew(Number(e.target.value))}
                  className="mt-1 w-full accent-rose-500"
                />
              </label>

              <div className="grid grid-cols-2 gap-2">
                <button
                  onClick={() => setInjectSurge((v) => !v)}
                  className={`flex items-center justify-center gap-1 rounded-md border px-2 py-1.5 text-xs font-medium ${
                    injectSurge
                      ? "border-rose-500 bg-rose-500/20 text-rose-200"
                      : "border-slate-700 bg-slate-950 text-slate-300"
                  }`}
                >
                  <Zap className="h-3.5 w-3.5" /> Surge {injectSurge ? "ON" : "OFF"}
                </button>
                <button
                  onClick={() => setInjectClosure((v) => !v)}
                  className={`rounded-md border px-2 py-1.5 text-xs font-medium ${
                    injectClosure
                      ? "border-rose-500 bg-rose-500/20 text-rose-200"
                      : "border-slate-700 bg-slate-950 text-slate-300"
                  }`}
                >
                  Closures {injectClosure ? "ON" : "OFF"}
                </button>
              </div>

              <button
                onClick={() => runSimulation(false)}
                disabled={loading}
                className="w-full rounded-lg bg-emerald-600 py-2 text-xs font-bold text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                {loading ? "Running Optimizer..." : "Run / Apply Scenario"}
              </button>

              {/* Playback & Time Scrubber */}
              {sim && (
                <div className="mt-1 space-y-2 border-t border-slate-800 pt-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-300">
                      Epoch {epochIdx + 1}/{sim.frames.length} ({currentFrame?.time_min ?? 0} min)
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        onClick={() => setPlaying((p) => !p)}
                        className="rounded bg-slate-800 p-1.5 hover:bg-slate-700"
                      >
                        {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                      </button>
                      <button
                        onClick={() => setSpeed((s) => (s >= 4 ? 1 : s * 2))}
                        className="rounded bg-slate-800 px-2 py-1 text-[11px] font-semibold"
                      >
                        {speed}x
                      </button>
                    </div>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={sim.frames.length - 1}
                    value={epochIdx}
                    onChange={(e) => {
                      setPlaying(false);
                      setEpochIdx(Number(e.target.value));
                    }}
                    className="w-full accent-emerald-500"
                  />
                  <div className="flex flex-wrap gap-1.5 text-[11px]">
                    {(["demand", "uncertainty", "coverage"] as MapLayerMode[]).map((m) => (
                      <button
                        key={m}
                        onClick={() => setLayerMode(m)}
                        className={`rounded px-2 py-0.5 capitalize ${
                          layerMode === m
                            ? "bg-cyan-600 text-white"
                            : "bg-slate-800 text-slate-300"
                        }`}
                      >
                        {m}
                      </button>
                    ))}
                    <button
                      onClick={() => setDarkTheme((d) => !d)}
                      className="ml-auto rounded bg-slate-800 p-1 text-slate-300"
                      title="Toggle map light/dark"
                    >
                      {darkTheme ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
                    </button>
                    <button
                      onClick={() => setCompareMode((c) => !c)}
                      className={`flex items-center gap-1 rounded px-2 py-0.5 ${
                        compareMode ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300"
                      }`}
                    >
                      <Columns2 className="h-3 w-3" /> Compare
                    </button>
                  </div>
                </div>
              )}
            </aside>

            {/* Center: Map(s) */}
            <main className="flex flex-col gap-3 lg:col-span-6">
              {currentFrame?.story_caption && (
                <div className="rounded-lg border border-indigo-500/40 bg-indigo-950/60 px-3 py-2 text-xs font-medium text-indigo-200">
                  {currentFrame.story_caption}
                </div>
              )}
              <div
                className={`grid min-h-[460px] flex-1 gap-3 ${
                  compareMode ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1"
                }`}
              >
                {geo && currentFrame ? (
                  <>
                    {compareMode && (
                      <ChennaiMap
                        geo={geo}
                        zones={currentFrame.zones}
                        units={currentFrame.left.units}
                        incidents={currentFrame.incidents}
                        dispatches={currentFrame.left.dispatches}
                        layerMode={layerMode}
                        darkTheme={darkTheme}
                        compact={true}
                        title={`Left: ${currentFrame.left.method.toUpperCase()} (Unmet ${(
                          currentFrame.left.metrics.unmet_fraction * 100
                        ).toFixed(1)}%)`}
                        onSelectDispatch={setSelectedDispatch}
                      />
                    )}
                    <ChennaiMap
                      geo={geo}
                      zones={currentFrame.zones}
                      units={currentFrame.right.units}
                      incidents={currentFrame.incidents}
                      dispatches={currentFrame.right.dispatches}
                      layerMode={layerMode}
                      darkTheme={darkTheme}
                      compact={compareMode}
                      title={`${compareMode ? "Right: " : ""}${currentFrame.right.method.toUpperCase()} (Unmet ${(
                        currentFrame.right.metrics.unmet_fraction * 100
                      ).toFixed(1)}%)`}
                      onSelectDispatch={setSelectedDispatch}
                    />
                  </>
                ) : (
                  <div className="flex h-full items-center justify-center rounded-xl border border-slate-800 bg-slate-900/50 text-sm text-slate-400">
                    {loading ? "Loading Chennai GIS & running simulation..." : "No simulation loaded."}
                  </div>
                )}
              </div>
            </main>

            {/* Right Panel: Metrics */}
            <aside className="rounded-xl border border-slate-800 bg-slate-900/70 lg:col-span-3">
              {currentFrame ? (
                <MetricsPanel methodFrame={currentFrame.right} label="Proposed (Ours)" />
              ) : (
                <div className="p-4 text-xs text-slate-400">Waiting for metrics...</div>
              )}
            </aside>
          </div>

          {/* Bottom: Live Compare Trajectory Chart */}
          {compareMode && sim && (
            <section className="mx-3 mb-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-bold uppercase tracking-wider text-slate-400">
                  Live Side-by-Side Comparison: Greedy vs. Proposed on Identical Stream
                </span>
                {currentFrame && (
                  <span className="text-slate-300">
                    Disparity Gap: Greedy {(currentFrame.left.metrics.max_min_gap * 100).toFixed(1)}%
                    vs Proposed{" "}
                    <strong className="text-emerald-400">
                      {(currentFrame.right.metrics.max_min_gap * 100).toFixed(1)}%
                    </strong>
                  </span>
                )}
              </div>
              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={diffChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="time_min" stroke="#94a3b8" fontSize={10} unit="m" />
                    <YAxis stroke="#94a3b8" fontSize={10} unit="%" domain={[0, 100]} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 11 }}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="greedy_unmet"
                      name="Greedy Unmet %"
                      stroke="#94a3b8"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="proposed_unmet"
                      name="Proposed Unmet %"
                      stroke="#10b981"
                      strokeWidth={2.2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="greedy_gap"
                      name="Greedy Disparity Gap %"
                      stroke="#f97316"
                      strokeDasharray="4 4"
                      strokeWidth={1.8}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="proposed_gap"
                      name="Proposed Disparity Gap %"
                      stroke="#38bdf8"
                      strokeDasharray="4 4"
                      strokeWidth={1.8}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}
        </div>
      )}

      <ExplainabilityDrawer
        dispatch={selectedDispatch}
        onClose={() => setSelectedDispatch(null)}
      />

      {/* First-Load "How to Read This" Modal */}
      {showHelp && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="max-w-lg rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl">
            <h2 className="text-lg font-bold text-white">How to Read This Dashboard</h2>
            <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-300">
              <li>
                <strong className="text-amber-300">1. Synthetic Research Prototype:</strong> Chennai
                boundaries, DEM elevation, waterways, road topology, and WorldPop density are real open
                data; demand, connectivity bias, and flood dynamics are controlled synthetic scenarios.
              </li>
              <li>
                <strong className="text-emerald-300">2. Map Layers:</strong> Switch between{" "}
                <em>Demand</em>, <em>Uncertainty</em> (80% conformal interval width), and{" "}
                <em>Reporting Coverage</em> (highlighting under-reported northern zones). Red outlines
                indicate flooded road closures.
              </li>
              <li>
                <strong className="text-cyan-300">3. Compare Mode & Explainability:</strong> Run Greedy
                vs. Proposed side-by-side on the exact same stream, or click any green unit / orange
                dispatch line to inspect the optimization & fairness rationale.
              </li>
            </ul>
            <div className="mt-5 flex justify-end gap-2">
              <button
                onClick={() => {
                  setShowHelp(false);
                  runSimulation(true);
                }}
                className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                Start 1-Click Demo
              </button>
              <button
                onClick={() => setShowHelp(false)}
                className="rounded-lg bg-slate-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-slate-600"
              >
                Explore Manually
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
