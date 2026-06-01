import Plot from "react-plotly.js";

export default function ModelBarChart({
  labels,
  passRates,
  title,
}: {
  labels: string[];
  passRates: number[];
  title: string;
}) {
  return (
    <Plot
      data={[
        {
          type: "bar",
          x: labels,
          y: passRates.map((p) => p * 100),
          marker: { color: "#38bdf8" },
          text: passRates.map((p) => `${(p * 100).toFixed(1)}%`),
          textposition: "outside",
        },
      ]}
      layout={{
        title: { text: title, font: { color: "#e2e8f0", size: 14 } },
        paper_bgcolor: "transparent",
        plot_bgcolor: "#0f172a",
        font: { color: "#94a3b8", size: 11 },
        yaxis: { title: "Pass@all %", gridcolor: "#334155", range: [0, 105] },
        xaxis: { tickangle: -25 },
        margin: { t: 40, b: 100, l: 50, r: 20 },
        height: 340,
      }}
      config={{ responsive: true, displayModeBar: false }}
      className="w-full"
    />
  );
}
