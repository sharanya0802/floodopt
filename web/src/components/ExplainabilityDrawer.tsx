import { X } from "lucide-react";
import type { DispatchExplanationItem } from "../types";

interface Props {
  dispatch: DispatchExplanationItem | null;
  onClose: () => void;
}

export function ExplainabilityDrawer({ dispatch, onClose }: Props) {
  if (!dispatch) return null;
  const fairnessDelta = dispatch.city_avg_served_ratio - dispatch.prior_served_ratio;

  return (
    <div className="fixed inset-y-0 right-0 z-50 w-96 border-l border-slate-800 bg-slate-900/95 p-5 shadow-2xl backdrop-blur">
      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
        <div>
          <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
            DISPATCH EXPLANATION
          </span>
          <h3 className="mt-1 text-base font-bold text-white">
            {dispatch.unit_id}: {dispatch.origin_id} → {dispatch.target_zone}
          </h3>
        </div>
        <button
          onClick={onClose}
          className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <div className="mt-4 space-y-4 text-sm">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-slate-200">
          {dispatch.summary_text}
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="text-xs text-slate-400">Est. Demand [80% CI]</div>
            <div className="mt-0.5 text-lg font-bold text-white">
              {dispatch.demand_mean.toFixed(1)}{" "}
              <span className="text-xs font-normal text-slate-400">
                [{dispatch.demand_q10.toFixed(1)}, {dispatch.demand_q90.toFixed(1)}]
              </span>
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="text-xs text-slate-400">Flooded Travel Time</div>
            <div className="mt-0.5 text-lg font-bold text-amber-300">
              {dispatch.travel_time_min.toFixed(1)} min
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="text-xs text-slate-400">Zone Urgency Weight</div>
            <div className="mt-0.5 text-lg font-bold text-rose-300">
              {dispatch.urgency.toFixed(2)}
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="text-xs text-slate-400">Prior Served vs City Avg</div>
            <div className="mt-0.5 text-lg font-bold text-cyan-300">
              {dispatch.prior_served_ratio.toFixed(2)} vs {dispatch.city_avg_served_ratio.toFixed(2)}
            </div>
          </div>
        </div>

        <div className="rounded-lg border border-indigo-500/30 bg-indigo-950/30 p-3">
          <div className="text-xs font-semibold uppercase tracking-wide text-indigo-300">
            Fairness Constraint Influence
          </div>
          <p className="mt-1 text-xs leading-relaxed text-slate-300">
            {fairnessDelta > 0.02
              ? `Zone ${dispatch.target_zone} was prioritized because its prior served fraction (${dispatch.prior_served_ratio.toFixed(2)}) lagged the city average (${dispatch.city_avg_served_ratio.toFixed(2)}) by ${fairnessDelta.toFixed(2)}.`
              : `Zone ${dispatch.target_zone} matched or exceeded city parity (${dispatch.prior_served_ratio.toFixed(2)} vs ${dispatch.city_avg_served_ratio.toFixed(2)}); selection driven by demand/urgency and travel time.`}
          </p>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Rejected Alternative
          </div>
          <div className="mt-1 text-sm font-semibold text-slate-200">
            {dispatch.rejected_alternative ?? "None"}
          </div>
          <p className="mt-1 text-xs text-slate-400">{dispatch.rejection_reason}</p>
        </div>
      </div>
    </div>
  );
}
