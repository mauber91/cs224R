export default function LambdaSlider({
  values,
  value,
  onChange,
}: {
  values: number[];
  value: number;
  onChange: (v: number) => void;
}) {
  const idx = values.findIndex((v) => Math.abs(v - value) < 1e-9);
  const safeIdx = idx >= 0 ? idx : 0;

  return (
    <div className="space-y-2">
      <label className="text-sm text-slate-300">
        Cost penalty λ = <span className="font-mono text-white">{value}</span>
      </label>
      <input
        type="range"
        min={0}
        max={values.length - 1}
        step={1}
        value={safeIdx}
        onChange={(e) => onChange(values[Number(e.target.value)]!)}
        className="w-full accent-emerald-500"
      />
      <div className="flex flex-wrap gap-1">
        {values.map((v) => (
          <button
            key={v}
            type="button"
            onClick={() => onChange(v)}
            className={`px-2 py-0.5 rounded text-xs font-mono ${
              Math.abs(v - value) < 1e-9
                ? "bg-emerald-600 text-white"
                : "bg-slate-800 text-slate-400 hover:text-white"
            }`}
          >
            {v}
          </button>
        ))}
      </div>
    </div>
  );
}
