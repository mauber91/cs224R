import ModelBarChart from "@/components/charts/ModelBarChart";
import TokenCostChart from "@/components/charts/TokenCostChart";
import { useData } from "@/data/DataContext";
import { passAllRate } from "@/lib/routing";
import { fmtUsd, pct } from "@/lib/parseCsv";
import type { ExpensivePreset } from "@/types";

const PRESETS: ExpensivePreset[] = ["qwen", "claude", "gpt", "deepseek"];

export default function Models() {
  const { tasks, routingRows, preset, setPreset, genSummary, manifest } =
    useData();

  const cheap7Pass = passAllRate(routingRows.map((r) => Number(r.cheap_7b_score)));
  const cheap9Pass = passAllRate(routingRows.map((r) => Number(r.cheap_9b_score)));
  const expPass = passAllRate(tasks.map((t) => t.expensive_score));
  const expMean = tasks.reduce((s, t) => s + t.expensive_score, 0) / (tasks.length || 1);
  const cheap7Mean =
    routingRows.reduce((s, r) => s + Number(r.cheap_7b_score), 0) /
    (routingRows.length || 1);

  const arms = [
    { name: "Qwen2.5-Coder-7B", pass: cheap7Pass, mean: cheap7Mean },
    {
      name: "Qwen3.5-9B",
      pass: cheap9Pass,
      mean:
        routingRows.reduce((s, r) => s + Number(r.cheap_9b_score), 0) /
        (routingRows.length || 1),
    },
    {
      name: manifest?.models[tasks[0]?.expensive_model ?? ""]?.display ?? "Expensive",
      pass: expPass,
      mean: expMean,
    },
  ];

  const chartTokenRows =
    genSummary?.models.map((m) => ({
      label: m.display,
      promptTokens: m.total_prompt_tokens ?? 0,
      completionTokens: m.total_completion_tokens ?? 0,
      costUsd: m.total_cost_usd ?? 0,
    })) ?? [];

  return (
    <div className="space-y-8">
      <section className="flex flex-wrap items-end gap-4 justify-between">
        <div>
          <h2 className="text-xl font-semibold text-white">Models</h2>
          <p className="text-sm text-slate-400">
            Quality and token/cost breakdown across all arms.
          </p>
        </div>
        <label className="text-sm text-slate-300">
          Expensive preset{" "}
          <select
            value={preset}
            onChange={(e) => setPreset(e.target.value as ExpensivePreset)}
            className="ml-2 rounded border border-slate-700 bg-slate-900 px-2 py-1"
          >
            {PRESETS.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </label>
      </section>

      <div className="grid md:grid-cols-2 gap-6">
        <ModelBarChart
          title="Pass@all by arm (current preset)"
          labels={arms.map((a) => a.name)}
          passRates={arms.map((a) => a.pass)}
        />
        <TokenCostChart rows={chartTokenRows} />
      </div>

      <section className="overflow-x-auto rounded-xl border border-slate-800">
        <table className="min-w-full text-sm">
          <thead className="bg-slate-900 text-slate-400">
            <tr>
              <th className="px-3 py-2 text-left">Arm</th>
              <th className="px-3 py-2 text-right">Pass@all</th>
              <th className="px-3 py-2 text-right">Mean score</th>
              <th className="px-3 py-2 text-right">Empty code</th>
              <th className="px-3 py-2 text-right">Med. out tok</th>
            </tr>
          </thead>
          <tbody>
            {genSummary?.models.map((m) => (
              <tr key={m.model_id} className="border-t border-slate-800">
                <td className="px-3 py-2 text-white">
                  {m.display}
                  {m.model_id.includes("deepseek") && (
                    <span className="text-amber-400 ml-1">*</span>
                  )}
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {pct(m.pass_all_rate)}
                </td>
                <td className="px-3 py-2 text-right font-mono text-slate-400">
                  —
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {pct(m.empty_code_rate)} ({m.empty_code_count})
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {Math.round(m.median_completion_tokens)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {manifest && (
        <p className="text-xs text-slate-500">
          * {manifest.deepseek_footnote}
        </p>
      )}

      <section className="overflow-x-auto rounded-xl border border-slate-800">
        <h3 className="px-3 py-2 text-sm font-medium text-slate-300 bg-slate-900">
          OpenRouter pricing ($/1M tokens)
        </h3>
        <table className="min-w-full text-sm">
          <thead className="bg-slate-900/80 text-slate-400">
            <tr>
              <th className="px-3 py-2 text-left">Model</th>
              <th className="px-3 py-2 text-right">Input</th>
              <th className="px-3 py-2 text-right">Output</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(manifest?.models ?? {}).map(([id, m]) => (
              <tr key={id} className="border-t border-slate-800">
                <td className="px-3 py-2">{m.display}</td>
                <td className="px-3 py-2 text-right font-mono">
                  {fmtUsd(m.price_in, 2)}
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {fmtUsd(m.price_out, 2)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
