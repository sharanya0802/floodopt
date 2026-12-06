import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

interface AuditSummaryRow {
  estimator: string;
  group: string;
  mae: number;
  bias: number;
  cov80: number;
  cov90: number;
  cov80_gap: number;
}

interface AuditZoneRow {
  estimator: string;
  zone_id: string;
  connectivity: number;
  group: string;
  mae: number;
  bias: number;
  cov80: number;
}

export function FairnessAuditPage() {
  const [summary, setSummary] = useState<AuditSummaryRow[]>([]);
  const [byZone, setByZone] = useState<AuditZoneRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/audit")
      .then((r) => r.json())
      .then((data) => {
        if (!data.available) {
          setError("Audit Parquet outputs not generated yet. Run `make audit` first.");
        } else {
          setSummary(data.summary ?? []);
          setByZone(data.by_zone ?? []);
        }
        setLoading(false);
      })
      .catch((e) => {
        setError(String(e));
        setLoading(false);
      });
  }, []);

  if (loading) return <div className="p-8 text-slate-300">Loading Phase 4 Fairness Audit...</div>;
  if (error) return <div className="p-8 text-amber-300">{error}</div>;

  const groups = ["Low", "Mid", "High"];
  const calData = groups.map((g) => {
    const row: Record<string, string | number> = { group: g };
    for (const est of ["naive_raw", "covariate_only", "bayesian_bias_corrected"]) {
      const found = summary.find((s) => s.group === g && s.estimator === est);
      row[est] = found ? Number((found.cov80 * 100).toFixed(1)) : 0;
    }
    return row;
  });

  const naiveZone = byZone.filter((r) => r.estimator === "naive_raw");
  const bayesZone = byZone.filter((r) => r.estimator === "bayesian_bias_corrected");

  return (
    <div className="space-y-6 p-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-white">Ethical AI Fairness & Calibration Audit</h2>
          <p className="text-sm text-slate-400">
            Evaluated on held-out seeds (`results/phase4_audit_*.parquet`, synthetic ground truth).
          </p>
        </div>
        <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-xs font-semibold text-amber-300">
          SYNTHETIC DATA AUDIT
        </span>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Reporting Coverage vs. Signed Demand Bias by Zone
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  type="number"
                  dataKey="connectivity"
                  name="Connectivity"
                  domain={[0.3, 0.95]}
                  stroke="#94a3b8"
                  fontSize={11}
                />
                <YAxis type="number" dataKey="bias" name="Bias" stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }}
                />
                <Legend />
                <ReferenceLine y={0} stroke="#cbd5e1" strokeDasharray="4 4" />
                <Scatter name="Naive Reports" data={naiveZone} fill="#ef4444" />
                <Scatter name="Bayesian Bias-Corr (Ours)" data={bayesZone} fill="#10b981" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Empirical 80% Conformal Interval Coverage by Connectivity Group
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={calData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="group" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }}
                />
                <Legend />
                <ReferenceLine y={80} stroke="#f59e0b" strokeDasharray="4 4" label="Nominal 80%" />
                <Bar dataKey="naive_raw" name="Naive Reports" fill="#ef4444" />
                <Bar dataKey="covariate_only" name="Covariate-Only" fill="#3b82f6" />
                <Bar dataKey="bayesian_bias_corrected" name="Bayesian + Conformal" fill="#10b981" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
        <table className="w-full text-left text-xs text-slate-300">
          <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
            <tr>
              <th className="px-4 py-2.5">Connectivity Group</th>
              <th className="px-4 py-2.5">Estimator</th>
              <th className="px-4 py-2.5">MAE</th>
              <th className="px-4 py-2.5">Signed Bias</th>
              <th className="px-4 py-2.5">80% Cov.</th>
              <th className="px-4 py-2.5">90% Cov.</th>
              <th className="px-4 py-2.5">80% Gap</th>
            </tr>
          </thead>
          <tbody>
            {summary.map((r, i) => (
              <tr key={i} className="border-b border-slate-800/60 hover:bg-slate-800/40">
                <td className="px-4 py-2 font-medium">{r.group}</td>
                <td className="px-4 py-2">{r.estimator}</td>
                <td className="px-4 py-2">{r.mae.toFixed(3)}</td>
                <td
                  className={`px-4 py-2 font-semibold ${
                    r.bias < -0.3 ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {r.bias >= 0 ? `+${r.bias.toFixed(3)}` : r.bias.toFixed(3)}
                </td>
                <td className="px-4 py-2">{(r.cov80 * 100).toFixed(1)}%</td>
                <td className="px-4 py-2">{(r.cov90 * 100).toFixed(1)}%</td>
                <td className="px-4 py-2">{(r.cov80_gap * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
