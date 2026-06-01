import { lazy, Suspense } from "react";
import { Route, Routes } from "react-router-dom";
import Layout from "@/components/Layout";
import { DataProvider } from "@/data/DataContext";
import Overview from "@/pages/Overview";
import Models from "@/pages/Models";
import Baselines from "@/pages/Baselines";
import Audit from "@/pages/Audit";

const Tasks = lazy(() => import("@/pages/Tasks"));

function PageFallback() {
  return <p className="text-slate-400 animate-pulse">Loading…</p>;
}

export default function App() {
  return (
    <DataProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="models" element={<Models />} />
          <Route path="baselines" element={<Baselines />} />
          <Route
            path="tasks"
            element={
              <Suspense fallback={<PageFallback />}>
                <Tasks />
              </Suspense>
            }
          />
          <Route path="audit" element={<Audit />} />
        </Route>
      </Routes>
    </DataProvider>
  );
}
