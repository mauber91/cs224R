import type { Data } from "plotly.js";
import Plot from "react-plotly.js";
import type { BaselineRow } from "@/types";
import { POLICY_STYLES } from "@/types";

const CURVE_POLICIES = new Set(["oracle", "random_matched", "supervised_router"]);

export default function ParetoChart({
  baselines,
  highlightLambda,
}: {
  baselines: BaselineRow[];
  highlightLambda?: number;
}) {
  const traces: Data[] = [];
  const policies = [...new Set(baselines.map((b) => b.policy))];

  for (const policy of policies) {
    const grp = baselines
      .filter((b) => b.policy === policy)
      .sort((a, b) => a.lambda - b.lambda);
    const style = POLICY_STYLES[policy] ?? { color: "#888" };
    const isCurve = CURVE_POLICIES.has(policy) && grp.length > 1;

    if (isCurve) {
      traces.push({
        type: "scatter",
        mode: "lines+markers",
        name: policy,
        x: grp.map((g) => g.avg_cost_norm),
        y: grp.map((g) => g.pass_rate),
        line: { color: style.color, width: policy === "oracle" ? 2.5 : 1.5 },
        marker: { color: style.color, size: 7 },
        text: grp.map(
          (g) =>
            `λ=${g.lambda}<br>pass=${(g.pass_rate * 100).toFixed(1)}%<br>cost=${g.avg_cost_norm.toFixed(3)}<br>esc=${(g.expensive_call_rate * 100).toFixed(1)}%`,
        ),
        hoverinfo: "text" as const,
      });
    } else {
      const pt = grp[0]!;
      traces.push({
        type: "scatter",
        mode: "markers",
        name: policy,
        x: [pt.avg_cost_norm],
        y: [pt.pass_rate],
        marker: {
          color: style.color,
          size: 11,
          symbol: style.symbol ?? "circle",
          line: policy === "always_cheap" ? { color: style.color, width: 2 } : undefined,
        },
        text: [
          `pass=${(pt.pass_rate * 100).toFixed(1)}%<br>cost=${pt.avg_cost_norm.toFixed(3)}`,
        ],
        hoverinfo: "text" as const,
      });
    }
  }

  if (highlightLambda != null) {
    const oraclePt = baselines.find(
      (b) => b.policy === "oracle" && Math.abs(b.lambda - highlightLambda) < 1e-9,
    );
    if (oraclePt) {
      traces.push({
        type: "scatter",
        mode: "markers",
        name: `oracle @ λ=${highlightLambda}`,
        x: [oraclePt.avg_cost_norm],
        y: [oraclePt.pass_rate],
        marker: {
          color: "#fff",
          size: 14,
          symbol: "star",
          line: { color: "#2ca02c", width: 2 },
        },
        hoverinfo: "skip",
        showlegend: false,
      });
    }
  }

  return (
    <Plot
      data={traces}
      layout={{
        title: { text: "Cost–quality Pareto", font: { color: "#e2e8f0", size: 14 } },
        paper_bgcolor: "transparent",
        plot_bgcolor: "#0f172a",
        font: { color: "#94a3b8", size: 11 },
        xaxis: { title: "Avg normalized cost", gridcolor: "#334155" },
        yaxis: { title: "Pass rate", gridcolor: "#334155" },
        legend: { orientation: "h", y: -0.25, font: { size: 10 } },
        margin: { t: 40, b: 80, l: 50, r: 20 },
        height: 360,
      }}
      config={{ responsive: true, displayModeBar: false }}
      className="w-full"
    />
  );
}
