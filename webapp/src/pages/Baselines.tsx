import ParetoChart from "@/components/charts/ParetoChart";
import RegretChart from "@/components/charts/RegretChart";
import ScoreGapChart from "@/components/charts/ScoreGapChart";
import LambdaSlider from "@/components/LambdaSlider";
import { useData } from "@/data/DataContext";
import { oracleMetrics } from "@/lib/routing";
import { pct } from "@/lib/parseCsv";
import type { BaselineRow, CheapArm } from "@/types";
import { useMemo } from "react";

export default function Baselines() {
  const {
    manifest,
    baselinesLive,
    baselinesCsv,
    tasks,
    lambda,
    setLambda,
    cheapArm,
    setCheapArm,
  } = useData();

  const baselines: BaselineRow[] = useMemo(
    () =>
      baselinesLive.map((b) => ({
        policy: b.policy,
        lambda: b.lambda,
        pass_rate: b.pass_rate,
        avg_cost_norm: b.avg_cost_norm,
        avg_reward: b.avg_reward,
        expensive_call_rate: b.expensive_call_rate,
        regret_to_oracle: b.regret_to_oracle,
      })),
    [baselinesLive],
  );

  const oracleAtLambda = oracleMetrics(tasks, lambda);

  const csvOracle = baselinesCsv.find(
    (b) => b.policy === "oracle" && Math.abs(b.lambda - lambda) < 1e-9,
  );

  return (
    <div className="space-y-8">
      <section>
        <h2 className="text-xl font-semibold text-white mb-1">
          Baselines &amp; Oracle
        </h2>
        <p className="text-sm text-slate-400 max-w-3xl">
          Oracle = per-task hindsight-optimal choice maximizing score − λ·cost.
          Compare prompt-only baselines against the λ-swept oracle frontier.
        </p>
      </section>

      <section className="grid md:grid-cols-2 gap-6">
        <LambdaSlider
          values={manifest?.lambda_values ?? [0.5]}
          value={lambda}
          onChange={setLambda}
        />
        <label className="text-sm text-slate-300 block">
          Cheap arm for live recompute{" "}
          <select
            value={cheapArm}
            onChange={(e) => setCheapArm(e.target.value as CheapArm)}
            className="ml-2 rounded border border-slate-700 bg-slate-900 px-2 py-1"
          >
            <option value="7b">Qwen2.5-Coder-7B</option>
            <option value="9b">Qwen3.5-9B</option>
          </select>
        </label>
      </section>

      <section className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <Metric label="Oracle pass rate" value={pct(oracleAtLambda.pass_rate)} />
        <Metric
          label="Escalation rate"
          value={pct(oracleAtLambda.expensive_call_rate)}
        />
        <Metric
          label="Norm. cost"
          value={oracleAtLambda.avg_cost_norm.toFixed(3)}
        />
        <Metric label="Avg reward" value={oracleAtLambda.avg_reward.toFixed(3)} />
      </section>

      {csvOracle && (
        <p className="text-xs text-slate-500">
          CSV parity @ λ={lambda}: pass{" "}
          {pct(csvOracle.pass_rate)} vs live {pct(oracleAtLambda.pass_rate)}
        </p>
      )}

      <div className="grid lg:grid-cols-2 gap-6">
        <ParetoChart baselines={baselines} highlightLambda={lambda} />
        <RegretChart baselines={baselines} />
      </div>
      <ScoreGapChart tasks={tasks} />
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="text-lg font-mono text-white">{value}</p>
    </div>
  );
}
