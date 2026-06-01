import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { fetchCsv, fetchJson } from "@/lib/parseCsv";
import { computeAllBaselines, prepareBinaryTasks } from "@/lib/routing";
import type {
  BaselineRow,
  BinaryTask,
  CheapArm,
  ExpensivePreset,
  GenerationsSummary,
  Manifest,
  RoutingRow,
} from "@/types";

interface DataState {
  loading: boolean;
  error: string | null;
  manifest: Manifest | null;
  genSummary: GenerationsSummary | null;
  preset: ExpensivePreset;
  setPreset: (p: ExpensivePreset) => void;
  cheapArm: CheapArm;
  setCheapArm: (a: CheapArm) => void;
  lambda: number;
  setLambda: (l: number) => void;
  routingRows: RoutingRow[];
  tasks: BinaryTask[];
  baselinesCsv: BaselineRow[];
  baselinesLive: ReturnType<typeof computeAllBaselines>;
  reload: () => void;
}

const DataContext = createContext<DataState | null>(null);

export function DataProvider({ children }: { children: ReactNode }) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [genSummary, setGenSummary] = useState<GenerationsSummary | null>(null);
  const [preset, setPreset] = useState<ExpensivePreset>("qwen");
  const [cheapArm, setCheapArm] = useState<CheapArm>("7b");
  const [lambda, setLambda] = useState(0.5);
  const [routingRows, setRoutingRows] = useState<RoutingRow[]>([]);
  const [baselinesCsv, setBaselinesCsv] = useState<BaselineRow[]>([]);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const m = await fetchJson<Manifest>("/data/manifest.json");
      setManifest(m);
      setPreset(m.default_preset);
      setCheapArm(m.default_cheap_arm);
      setLambda(0.5);

      const [routing, baselines, gen] = await Promise.all([
        fetchCsv<RoutingRow>(`/data/mbpp_routing_${m.default_preset}.csv`),
        fetchCsv<BaselineRow>("/data/baselines.csv"),
        fetchJson<GenerationsSummary>("/data/generations_summary.json").catch(
          () => null,
        ),
      ]);
      setRoutingRows(routing);
      setBaselinesCsv(baselines);
      setGenSummary(gen);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const loadPreset = useCallback(async (p: ExpensivePreset) => {
    try {
      const [routing, bl] = await Promise.all([
        fetchCsv<RoutingRow>(`/data/mbpp_routing_${p}.csv`),
        fetchCsv<BaselineRow>(
          p === "qwen" ? "/data/baselines.csv" : `/data/baselines_${p}.csv`,
        ),
      ]);
      setRoutingRows(routing);
      setBaselinesCsv(bl);
      setPreset(p);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const tasks = useMemo(
    () => prepareBinaryTasks(routingRows, cheapArm),
    [routingRows, cheapArm],
  );

  const baselinesLive = useMemo(() => {
    if (!manifest) return [];
    return computeAllBaselines(tasks, manifest.lambda_values);
  }, [tasks, manifest]);

  const value: DataState = {
    loading,
    error,
    manifest,
    genSummary,
    preset,
    setPreset: (p) => void loadPreset(p),
    cheapArm,
    setCheapArm,
    lambda,
    setLambda,
    routingRows,
    tasks,
    baselinesCsv,
    baselinesLive,
    reload: load,
  };

  return <DataContext.Provider value={value}>{children}</DataContext.Provider>;
}

export function useData() {
  const ctx = useContext(DataContext);
  if (!ctx) throw new Error("useData outside DataProvider");
  return ctx;
}
