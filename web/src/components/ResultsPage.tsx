import { useEffect, useState } from "react";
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

interface MainSummaryRow {
  scenario: string;
  scenario_label: string;
  method: string;
  is_oracle: boolean;
  n_seeds: number;
  unmet_fraction_mean: number;
  unmet_fraction_ci_lo: number;
  unmet_fraction_ci_hi: number;
  max_min_gap_mean: number;
  max_min_gap_ci_lo: number;
  max_min_gap_ci_hi: number;
  gini_mean: number;
  worst_zone_served_mean: number;
  reassignment_count_mean: number;
  p95_solve_ms_mean: number;
}

interface ParetoPoint {
  uncertainty_mode: string;
  lambda_fair: number;
  unmet_fraction: number;
  max_min_gap: number;
}

export function ResultsPage() {
  const [summary, setSummary] = useState<MainSummaryRow[]>([]);
  const [pareto, setPareto] = useState<ParetoPoint[]>([]);
  const [meta, setMeta] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/results")
      .then((r) => r.json())
      .then((data) => {
        if (!data.available) {
          setError("Experiment Parquet results not found. Run `make reproduce-quick` or `make reproduce`.");
        } else {
          setSummary(data.main_summary ?? []);
          setPareto(data.pareto ?? []);
          setMeta(data.metadata ?? null);
        }
        setLoading(false);
      })
      .catch((e) => {
        setError(String(e));
        setLoading(false);
      });
  }, []);

  if (loading) return <div className="p-8 text-slate-300">Loading Research Results...</div>;
  if (error) return <div className="p-8 text-amber-300">{error}</div>;

  const detPareto = pareto
    .filter((p) => p.uncertainty_mode === "deterministic")
    .sort((a, b) => a.lambda_fair - b.lambda_fair);
  const cvarPareto = pareto
    .filter((p) => p.uncertainty_mode === "stochastic_cvar")
    .sort((a, b) => a.lambda_fair - b.lambda_fair);

  return (
    <div className="space-y-6 p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">
            Experimental Results & Pareto Frontier
          </h2>
          <p className="text-sm text-slate-400">
            Loaded directly from `results/*.parquet` —{" "}
            {meta ? `mode=${String(meta.mode)}, seeds=${Array.isArray(meta.seeds) ? meta.seeds.length : "?"}, git=${String(meta.git_hash)}` : ""}
          </p>
        </div>
        <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-xs font-semibold text-amber-300">
          SYNTHETIC DATA BENCHMARK
        </span>
      </div>

      {pareto.length > 0 && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h3 className="mb-3 text-sm font-semibold text-slate-200">
              Efficiency–Equity Sensitivity Sweep (Unmet Demand vs. Fairness Weight λ)
            </h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="lambda_fair"
                    type="number"
                    stroke="#94a3b8"
                    fontSize={11}
                    allowDuplicatedCategory={false}
                  />
                  <YAxis stroke="#94a3b8" fontSize={11} domain={["auto", "auto"]} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }}
                  />
                  <Legend />
                  <Line
                    data={detPareto}
                    dataKey="unmet_fraction"
                    name="Deterministic Unmet"
                    stroke="#3b82f6"
                    strokeWidth={2}
                  />
                  <Line
                    data={cvarPareto}
                    dataKey="unmet_fraction"
                    name="Stochastic + CVaR Unmet"
                    stroke="#10b981"
                    strokeWidth={2}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h3 className="mb-3 text-sm font-semibold text-slate-200">
              Disparity Gap vs. Fairness Weight λ
            </h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="lambda_fair"
                    type="number"
                    stroke="#94a3b8"
                    fontSize={11}
                    allowDuplicatedCategory={false}
                  />
                  <YAxis stroke="#94a3b8" fontSize={11} domain={["auto", "auto"]} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }}
                  />
                  <Legend />
                  <Line
                    data={detPareto}
                    dataKey="max_min_gap"
                    name="Deterministic Gap"
                    stroke="#3b82f6"
                    strokeWidth={2}
                  />
                  <Line
                    data={cvarPareto}
                    dataKey="max_min_gap"
                    name="Stochastic + CVaR Gap"
                    stroke="#10b981"
                    strokeWidth={2}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
        <table className="w-full text-left text-xs text-slate-300">
          <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
            <tr>
              <th className="px-3 py-2.5">Scenario</th>
              <th className="px-3 py-2.5">Method</th>
              <th className="px-3 py-2.5">Unmet Frac (95% CI)</th>
              <th className="px-3 py-2.5">Max–Min Gap (95% CI)</th>
              <th className="px-3 py-2.5">Gini</th>
              <th className="px-3 py-2.5">Worst-Zone</th>
              <th className="px-3 py-2.5">Reassign.</th>
              <th className="px-3 py-2.5">P95 Solve</th>
            </tr>
          </thead>
          <tbody>
            {summary.map((r, i) => (
              <tr
                key={i}
                className={`border-b border-slate-800/60 ${
                  r.method === "proposed" ? "bg-emerald-950/25 font-semibold" : "hover:bg-slate-800/40"
                }`}
              >
                <td className="px-3 py-2">{r.scenario_label}</td>
                <td className="px-3 py-2">
                  {r.method}
                  {r.is_oracle && (
                    <span className="ml-1.5 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                      Unattainable
                    </span>
                  )}
                </td>
                <td className="px-3 py-2">
                  {r.unmet_fraction_mean.toFixed(3)}{" "}
                  <span className="text-slate-500">
                    [{r.unmet_fraction_ci_lo.toFixed(3)}, {r.unmet_fraction_ci_hi.toFixed(3)}]
                  </span>
                </td>
                <td className="px-3 py-2">
                  {r.max_min_gap_mean.toFixed(3)}{" "}
                  <span className="text-slate-500">
                    [{r.max_min_gap_ci_lo.toFixed(3)}, {r.max_min_gap_ci_hi.toFixed(3)}]
                  </span>
                </td>
                <td className="px-3 py-2">{r.gini_mean.toFixed(3)}</td>
                <td className="px-3 py-2">{r.worst_zone_served_mean.toFixed(3)}</td>
                <td className="px-3 py-2">{r.reassignment_count_mean.toFixed(1)}</td>
                <td className="px-3 py-2">{r.p95_solve_ms_mean.toFixed(1)} ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
