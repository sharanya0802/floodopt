import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { MethodFrame } from "../types";

interface Props {
  methodFrame: MethodFrame;
  label: string;
}

export function MetricsPanel({ methodFrame, label }: Props) {
  const m = methodFrame.metrics;
  const zoneBars = Object.entries(methodFrame.per_zone_served_fraction)
    .map(([zone_id, served]) => ({ zone_id, served: Number((served * 100).toFixed(1)) }))
    .sort((a, b) => a.served - b.served);

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto p-3">
      <div className="flex items-center justify-between">
        <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
          Metrics — {label}
        </span>
        <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-emerald-300">
          {m.solve_time_ms.toFixed(1)} ms | gap {(m.mip_gap * 100).toFixed(1)}%
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <div
          className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5"
          title="Fraction of true cumulative rescue demand not yet served"
        >
          <div className="text-[11px] text-slate-400">Unmet Demand</div>
          <div className="text-lg font-bold text-white">
            {(m.unmet_fraction * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-500">
            {m.unmet_demand.toFixed(0)} / {m.total_true_demand.toFixed(0)} units
          </div>
        </div>

        <div
          className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5"
          title="Worst-served active-need zone fraction and Gini inequality across zones"
        >
          <div className="text-[11px] text-slate-400">Disparity (Gini / Worst)</div>
          <div className="text-lg font-bold text-amber-300">
            {m.gini.toFixed(3)} / {(m.worst_zone_served * 100).toFixed(0)}%
          </div>
          <div className="text-[11px] text-slate-500">
            Max–Min gap: {(m.max_min_gap * 100).toFixed(0)}%
          </div>
        </div>

        <div
          className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5"
          title="Mean elapsed minutes between incident occurrence and rescue arrival"
        >
          <div className="text-[11px] text-slate-400">Avg Response Time</div>
          <div className="text-base font-bold text-cyan-300">
            {m.mean_response_time_min.toFixed(1)} min
          </div>
        </div>

        <div
          className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5"
          title="Number of times units switched target zone between epochs"
        >
          <div className="text-[11px] text-slate-400">Reassignments</div>
          <div className="text-base font-bold text-slate-200">{m.reassignment_count}</div>
        </div>
      </div>

      <div className="flex-1 rounded-lg border border-slate-800 bg-slate-900/80 p-2.5">
        <div className="mb-1 text-xs font-semibold text-slate-300">
          Served Fraction by Zone (Sorted)
        </div>
        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={zoneBars} layout="vertical" margin={{ left: 0, right: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis type="number" domain={[0, 100]} stroke="#94a3b8" fontSize={10} unit="%" />
              <YAxis dataKey="zone_id" type="category" stroke="#94a3b8" fontSize={10} width={34} />
              <Tooltip
                contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 11 }}
              />
              <Bar dataKey="served" name="Served %">
                {zoneBars.map((entry, idx) => (
                  <Cell
                    key={idx}
                    fill={
                      entry.served < 35 ? "#ef4444" : entry.served < 65 ? "#f59e0b" : "#10b981"
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
