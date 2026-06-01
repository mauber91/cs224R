import { NavLink, Outlet } from "react-router-dom";
import { useData } from "@/data/DataContext";

const NAV = [
  { to: "/", label: "Overview" },
  { to: "/models", label: "Models" },
  { to: "/baselines", label: "Baselines" },
  { to: "/tasks", label: "Tasks" },
  { to: "/audit", label: "Audit" },
];

export default function Layout() {
  const { loading, error, manifest, reload } = useData();

  return (
    <div className="min-h-screen flex flex-col">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center gap-4 justify-between">
          <div>
            <h1 className="text-lg font-semibold text-white">
              CS224R Milestone Dashboard
            </h1>
            <p className="text-xs text-slate-400">
              Cost-aware bandit routing · MBPP sanitized
            </p>
          </div>
          <nav className="flex flex-wrap gap-1">
            {NAV.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                className={({ isActive }) =>
                  `px-3 py-1.5 rounded-md text-sm transition-colors ${
                    isActive
                      ? "active-nav"
                      : "text-slate-400 hover:text-white hover:bg-slate-800"
                  }`
                }
              >
                {label}
              </NavLink>
            ))}
          </nav>
        </div>
        {manifest && (
          <p className="max-w-7xl mx-auto px-4 pb-2 text-xs text-slate-500">
            Data built {new Date(manifest.built_at).toLocaleString()} ·{" "}
            {manifest.task_count} tasks
          </p>
        )}
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-6">
        {loading && (
          <p className="text-slate-400 animate-pulse">Loading experiment data…</p>
        )}
        {error && (
          <div className="rounded-lg border border-red-800 bg-red-950/50 p-4 mb-4">
            <p className="text-red-300">{error}</p>
            <button
              type="button"
              onClick={reload}
              className="mt-2 text-sm underline text-red-200"
            >
              Retry (run npm run prepare-data if files missing)
            </button>
          </div>
        )}
        {!loading && !error && <Outlet />}
      </main>
    </div>
  );
}
