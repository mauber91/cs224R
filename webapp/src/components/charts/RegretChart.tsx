import type { Data } from "plotly.js";
import Plot from "react-plotly.js";
import type { BaselineRow } from "@/types";
import { POLICY_STYLES } from "@/types";

function lambdaLabel(v: number): string {
  return v === 0 ? "0" : Number.isInteger(v) ? String(v) : String(v);
}

export default function RegretChart({ baselines }: { baselines: BaselineRow[] }) {
  const policies = [...new Set(baselines.map((b) => b.policy))].filter(
    (p) => p !== "oracle",
  );
  const lamValues = [...new Set(baselines.map((b) => b.lambda))].sort(
    (a, b) => a - b,
  );
  const xIdx = lamValues.map((_, i) => i);

  const traces: Data[] = policies.map((policy) => {
    const grp = baselines
      .filter((b) => b.policy === policy)
      .sort((a, b) => a.lambda - b.lambda);
    const style = POLICY_STYLES[policy] ?? { color: "#888" };
    return {
      type: "scatter",
      mode: "lines+markers",
      name: policy,
      x: grp.map((g) => lamValues.indexOf(g.lambda)),
      y: grp.map((g) => g.regret_to_oracle),
      line: { color: style.color, width: 1.5 },
      marker: { color: style.color, size: 6, symbol: style.symbol ?? "circle" },
    };
  });

  traces.push({
    type: "scatter",
    mode: "lines",
    name: "oracle",
    x: xIdx,
    y: xIdx.map(() => 0),
    line: { color: "#2ca02c", dash: "dash", width: 1 },
  });

  return (
    <Plot
      data={traces}
      layout={{
        title: { text: "Regret vs λ", font: { color: "#e2e8f0", size: 14 } },
        paper_bgcolor: "transparent",
        plot_bgcolor: "#0f172a",
        font: { color: "#94a3b8", size: 11 },
        xaxis: {
          title: "λ (pre-registered grid)",
          tickmode: "array",
          tickvals: xIdx,
          ticktext: lamValues.map(lambdaLabel),
          gridcolor: "#334155",
        },
        yaxis: { title: "Regret to oracle", gridcolor: "#334155" },
        legend: { orientation: "h", y: -0.25, font: { size: 10 } },
        margin: { t: 40, b: 80, l: 50, r: 20 },
        height: 360,
      }}
      config={{ responsive: true, displayModeBar: false }}
      className="w-full"
    />
  );
}
