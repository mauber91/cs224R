import Plot from "react-plotly.js";

export interface TokenRow {
  label: string;
  promptTokens: number;
  completionTokens: number;
  costUsd: number;
}

export default function TokenCostChart({ rows }: { rows: TokenRow[] }) {
  return (
    <Plot
      data={[
        {
          type: "bar",
          name: "Prompt tokens",
          x: rows.map((r) => r.label),
          y: rows.map((r) => r.promptTokens),
          marker: { color: "#6366f1" },
        },
        {
          type: "bar",
          name: "Completion tokens",
          x: rows.map((r) => r.label),
          y: rows.map((r) => r.completionTokens),
          marker: { color: "#f97316" },
        },
      ]}
      layout={{
        barmode: "stack",
        title: {
          text: "Token usage by arm",
          font: { color: "#e2e8f0", size: 14 },
        },
        paper_bgcolor: "transparent",
        plot_bgcolor: "#0f172a",
        font: { color: "#94a3b8", size: 11 },
        yaxis: { title: "Tokens", gridcolor: "#334155" },
        xaxis: { tickangle: -25 },
        legend: { orientation: "h", y: -0.25 },
        margin: { t: 40, b: 100, l: 60, r: 20 },
        height: 360,
      }}
      config={{ responsive: true, displayModeBar: false }}
      className="w-full"
    />
  );
}
