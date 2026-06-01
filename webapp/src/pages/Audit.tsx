import Plot from "react-plotly.js";
import { useData } from "@/data/DataContext";
import { pct } from "@/lib/parseCsv";

export default function Audit() {
  const { genSummary, manifest } = useData();

  const expensive = genSummary?.models.filter((m) => m.role === "expensive") ?? [];

  return (
    <div className="space-y-8">
      <section>
        <h2 className="text-xl font-semibold text-white mb-1">Audit</h2>
        <p className="text-sm text-slate-400 max-w-3xl">
          Data-quality findings from the research log: empty codes, token caps,
          and pipeline fixes.
        </p>
      </section>

      <section className="grid md:grid-cols-2 gap-6">
        <Plot
          data={[
            {
              type: "bar",
              x: expensive.map((m) => m.display),
              y: expensive.map((m) => m.empty_code_rate * 100),
              marker: {
                color: expensive.map((m) =>
                  m.model_id.includes("deepseek") ? "#ef4444" : "#38bdf8",
                ),
              },
              text: expensive.map(
                (m) => `${(m.empty_code_rate * 100).toFixed(1)}%`,
              ),
              textposition: "outside",
            },
          ]}
          layout={{
            title: {
              text: "Empty code rate (expensive arms)",
              font: { color: "#e2e8f0", size: 14 },
            },
            paper_bgcolor: "transparent",
            plot_bgcolor: "#0f172a",
            font: { color: "#94a3b8", size: 11 },
            yaxis: { title: "% empty", gridcolor: "#334155" },
            margin: { t: 40, b: 80, l: 50, r: 20 },
            height: 320,
          }}
          config={{ displayModeBar: false }}
        />

        <Plot
          data={[
            {
              type: "box",
              name: "completion tokens",
              x: expensive.map((m) => m.display),
              y: expensive.map((m) => m.median_completion_tokens),
              boxpoints: false,
              marker: { color: "#a78bfa" },
            },
          ]}
          layout={{
            title: {
              text: "Median completion tokens (expensive)",
              font: { color: "#e2e8f0", size: 14 },
            },
            paper_bgcolor: "transparent",
            plot_bgcolor: "#0f172a",
            font: { color: "#94a3b8", size: 11 },
            yaxis: { title: "Tokens", gridcolor: "#334155" },
            margin: { t: 40, b: 80, l: 50, r: 20 },
            height: 320,
          }}
          config={{ displayModeBar: false }}
        />
      </section>

      <section className="rounded-xl border border-slate-800 overflow-hidden">
        <table className="min-w-full text-sm">
          <thead className="bg-slate-900 text-slate-400">
            <tr>
              <th className="px-3 py-2 text-left">Model</th>
              <th className="px-3 py-2 text-right">Empty</th>
              <th className="px-3 py-2 text-right">At 2048 cap</th>
              <th className="px-3 py-2 text-right">Max out tok</th>
              <th className="px-3 py-2 text-right">Pass@all</th>
            </tr>
          </thead>
          <tbody>
            {expensive.map((m) => (
              <tr key={m.model_id} className="border-t border-slate-800">
                <td className="px-3 py-2 text-white">{m.display}</td>
                <td className="px-3 py-2 text-right font-mono">
                  {m.empty_code_count} ({pct(m.empty_code_rate)})
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {m.at_cap_2048_count}
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {m.max_completion_tokens.toLocaleString()}
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {pct(m.pass_all_rate)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="space-y-3 text-sm text-slate-300">
        <h3 className="font-medium text-white">Pipeline timeline</h3>
        <ul className="list-disc pl-5 space-y-2">
          <li>
            <strong>v0 (~7% pass):</strong> fence extraction bugs, 1024 token cap,
            loose prompting — not model failure alone.
          </li>
          <li>
            <strong>Post-fix:</strong> robust extract_code, strict system prompt,
            visible test in prompt, max_tokens=2048 for API.
          </li>
          <li>
            <strong>2048 audit:</strong> adequate for Claude/GPT; 4 GPT empty
            cap-fills; DeepSeek 21% empty codes dominate low score.
          </li>
          <li>
            <strong>9B local:</strong> default thinking filled max_tokens every
            call — fixed with server thinking off + 256 client cap.
          </li>
        </ul>
        {manifest && (
          <p className="text-xs text-amber-200/80 border border-amber-900/50 rounded-lg p-3">
            * DeepSeek: {manifest.deepseek_footnote}
          </p>
        )}
      </section>
    </div>
  );
}
