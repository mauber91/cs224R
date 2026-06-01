import { useCallback, useEffect, useMemo, useRef } from "react";
import { AgGridReact } from "ag-grid-react";
import {
  AllCommunityModule,
  ModuleRegistry,
  type ColDef,
  type GridReadyEvent,
  type RowClickedEvent,
} from "ag-grid-community";
import "ag-grid-community/styles/ag-grid.css";
import "ag-grid-community/styles/ag-theme-quartz.css";

ModuleRegistry.registerModules([AllCommunityModule]);

export type TaskGridRow = {
  task_id: number;
  promptPreview: string;
  cheap_score: number;
  expensive_score: number;
  score_gap: number;
  oracle: string;
  emptyExp: boolean;
};

type TasksGridProps = {
  rows: TaskGridRow[];
  lambda: number;
  quickFilter: string;
  onQuickFilterChange: (v: string) => void;
  onTaskSelect: (taskId: number) => void;
};

export default function TasksGrid({
  rows,
  lambda,
  quickFilter,
  onQuickFilterChange,
  onTaskSelect,
}: TasksGridProps) {
  const gridRef = useRef<AgGridReact<TaskGridRow>>(null);

  const columnDefs = useMemo<ColDef<TaskGridRow>[]>(
    () => [
      {
        field: "task_id",
        headerName: "Task",
        width: 88,
        pinned: "left",
        sortable: true,
        filter: "agNumberColumnFilter",
        cellClass: "font-mono text-sky-400",
      },
      {
        field: "promptPreview",
        headerName: "Prompt",
        flex: 2,
        minWidth: 220,
        sortable: true,
        filter: true,
        tooltipField: "promptPreview",
      },
      {
        field: "cheap_score",
        headerName: "Cheap",
        width: 88,
        sortable: true,
        valueFormatter: (p) => Number(p.value).toFixed(2),
      },
      {
        field: "expensive_score",
        headerName: "Expensive",
        width: 100,
        sortable: true,
        valueFormatter: (p) => Number(p.value).toFixed(2),
      },
      {
        field: "score_gap",
        headerName: "Gap",
        width: 80,
        sortable: true,
        valueFormatter: (p) => Number(p.value).toFixed(2),
      },
      {
        field: "oracle",
        headerName: `Oracle @ λ=${lambda}`,
        width: 130,
        sortable: true,
        filter: true,
      },
    ],
    [lambda],
  );

  const defaultColDef = useMemo<ColDef>(
    () => ({
      resizable: true,
      suppressMovable: true,
    }),
    [],
  );

  const onRowClicked = useCallback(
    (e: RowClickedEvent<TaskGridRow>) => {
      if (e.data?.task_id != null) onTaskSelect(e.data.task_id);
    },
    [onTaskSelect],
  );

  const onGridReady = useCallback(
    (e: GridReadyEvent) => {
      e.api.setGridOption("quickFilterText", quickFilter);
    },
    [quickFilter],
  );

  useEffect(() => {
    gridRef.current?.api?.setGridOption("quickFilterText", quickFilter);
  }, [quickFilter]);

  return (
    <div className="space-y-3">
      <input
        type="search"
        value={quickFilter}
        onChange={(e) => onQuickFilterChange(e.target.value)}
        placeholder="Quick filter (task id or prompt)…"
        className="w-full max-w-md rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white placeholder:text-slate-500"
      />
      <div
        className="ag-theme-quartz-dark rounded-xl overflow-hidden border border-slate-800"
        style={{ height: 520, width: "100%" }}
      >
        <AgGridReact<TaskGridRow>
          ref={gridRef}
          rowData={rows}
          columnDefs={columnDefs}
          defaultColDef={defaultColDef}
          getRowId={(p) => String(p.data.task_id)}
          rowHeight={40}
          headerHeight={36}
          animateRows={false}
          suppressCellFocus
          onRowClicked={onRowClicked}
          onGridReady={onGridReady}
          quickFilterText={quickFilter}
          rowSelection={{ mode: "singleRow", enableClickSelection: true }}
        />
      </div>
    </div>
  );
}
