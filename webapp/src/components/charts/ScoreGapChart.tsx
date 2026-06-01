import Plot from "react-plotly.js";
import type { BinaryTask } from "@/types";

export default function ScoreGapChart({ tasks }: { tasks: BinaryTask[] }) {
  const pos = tasks.filter((t) => t.score_gap > 0);
  const neg = tasks.filter((t) => t.score_gap < 0);
  const ties = tasks.filter((t) => t.score_gap === 0);

  return (
    <Plot
      data={[
        {
          type: "histogram",
          name: `expensive better (${pos.length})`,
          x: pos.map((t) => t.score_gap),
          marker: { color: "#ff7f0e" },
          opacity: 0.85,
        },
        {
          type: "histogram",
          name: `cheap better (${neg.length})`,
          x: neg.map((t) => t.score_gap),
          marker: { color: "#1f77b4" },
          opacity: 0.85,
        },
        {
          type: "bar",
          name: `tie (${ties.length})`,
          x: ["0"],
          y: [ties.length],
          marker: { color: "#888888" },
          width: 0.04,
        },
      ]}
      layout={{
        barmode: "overlay",
        title: {
          text: "Per-task score gap",
          font: { color: "#e2e8f0", size: 14 },
        },
        paper_bgcolor: "transparent",
        plot_bgcolor: "#0f172a",
        font: { color: "#94a3b8", size: 11 },
        xaxis: { title: "expensive − cheap score", gridcolor: "#334155" },
        yaxis: { title: "Count", gridcolor: "#334155" },
        legend: { orientation: "h", y: -0.2, font: { size: 10 } },
        margin: { t: 40, b: 70, l: 50, r: 20 },
        height: 360,
      }}
      config={{ responsive: true, displayModeBar: false }}
      className="w-full"
    />
  );
}
