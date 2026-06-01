import { useCallback, useMemo, useState } from "react";
import TasksGrid, { type TaskGridRow } from "@/components/TasksGrid";
import { useData } from "@/data/DataContext";
import { oracleAction } from "@/lib/routing";
import { pct } from "@/lib/parseCsv";
import type { RoutingRow } from "@/types";

type FilterKind = "all" | "exp_wins" | "cheap_wins" | "tie" | "empty_exp";

const PROMPT_PREVIEW_LEN = 120;

export default function Tasks() {
  const { tasks, lambda, routingRows } = useData();
  const [filter, setFilter] = useState<FilterKind>("all");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [quickFilter, setQuickFilter] = useState("");

  const routingById = useMemo(
    () => new Map(routingRows.map((r) => [Number(r.task_id), r])),
    [routingRows],
  );

  /** Slim rows for AG Grid — no full code/prompt blobs in cell renderers. */
  const gridRows = useMemo<TaskGridRow[]>(() => {
    return tasks.map((t) => ({
      task_id: t.task_id,
      promptPreview:
        t.prompt.length > PROMPT_PREVIEW_LEN
          ? `${t.prompt.slice(0, PROMPT_PREVIEW_LEN)}…`
          : t.prompt,
      cheap_score: t.cheap_score,
      expensive_score: t.expensive_score,
      score_gap: t.score_gap,
      oracle:
        oracleAction(
          t.cheap_score,
          t.cheap_cost_norm,
          t.expensive_score,
          t.expensive_cost_norm,
          lambda,
        ) === 1
          ? "expensive"
          : "cheap",
      emptyExp: !t.expensive_code?.trim(),
    }));
  }, [tasks, lambda]);

  const filteredRows = useMemo(() => {
    switch (filter) {
      case "exp_wins":
        return gridRows.filter((r) => r.score_gap > 0);
      case "cheap_wins":
        return gridRows.filter((r) => r.score_gap < 0);
      case "tie":
        return gridRows.filter((r) => r.score_gap === 0);
      case "empty_exp":
        return gridRows.filter((r) => r.emptyExp);
      default:
        return gridRows;
    }
  }, [gridRows, filter]);

  const onTaskSelect = useCallback((taskId: number) => {
    setSelectedId(taskId);
  }, []);

  const row: RoutingRow | undefined = selectedId
    ? routingById.get(selectedId)
    : undefined;

  return (
    <div className="space-y-6">
      <section>
        <h2 className="text-xl font-semibold text-white mb-1">Task Explorer</h2>
        <p className="text-sm text-slate-400">
          {filteredRows.length} tasks · click a row for code detail (AG Grid
          virtualized)
        </p>
      </section>

      <div className="flex flex-wrap gap-2">
        {(
          [
            ["all", "All"],
            ["exp_wins", "Expensive wins"],
            ["cheap_wins", "Cheap wins"],
            ["tie", "Tie"],
            ["empty_exp", "Empty expensive code"],
          ] as const
        ).map(([k, label]) => (
          <button
            key={k}
            type="button"
            onClick={() => setFilter(k)}
            className={`px-3 py-1 rounded-full text-xs ${
              filter === k
                ? "bg-emerald-700 text-white"
                : "bg-slate-800 text-slate-400"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <TasksGrid
        rows={filteredRows}
        lambda={lambda}
        quickFilter={quickFilter}
        onQuickFilterChange={setQuickFilter}
        onTaskSelect={onTaskSelect}
      />

      {selectedId != null && row && (
        <aside className="rounded-xl border border-slate-700 bg-slate-900 p-4 space-y-4">
          <div className="flex justify-between items-start">
            <h3 className="font-medium text-white">Task {selectedId}</h3>
            <button
              type="button"
              onClick={() => setSelectedId(null)}
              className="text-slate-400 hover:text-white text-sm"
            >
              Close
            </button>
          </div>
          <p className="text-sm text-slate-300 whitespace-pre-wrap">
            {String(row.prompt ?? "")}
          </p>
          <div className="grid md:grid-cols-3 gap-4 text-xs">
            <CodeBlock
              title="Qwen2.5-Coder-7B"
              score={Number(row.cheap_7b_score)}
              code={String(row.cheap_7b_code ?? "")}
            />
            <CodeBlock
              title="Qwen3.5-9B"
              score={Number(row.cheap_9b_score)}
              code={String(row.cheap_9b_code ?? "")}
            />
            <CodeBlock
              title="Expensive"
              score={Number(row.expensive_score)}
              code={String(row.expensive_code ?? "")}
            />
          </div>
        </aside>
      )}
    </div>
  );
}

function CodeBlock({
  title,
  score,
  code,
}: {
  title: string;
  score: number;
  code: string;
}) {
  return (
    <div>
      <p className="text-slate-400 mb-1">
        {title} · score {score.toFixed(2)} · {pct(score >= 1 ? 1 : 0)}
      </p>
      <pre className="rounded bg-slate-950 p-2 overflow-x-auto max-h-48 text-slate-200">
        {code || "(empty)"}
      </pre>
    </div>
  );
}
