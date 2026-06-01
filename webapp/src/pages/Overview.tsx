import KpiCard from "@/components/KpiCard";
import { useData } from "@/data/DataContext";
import { passAllRate } from "@/lib/routing";
import { pct } from "@/lib/parseCsv";

export default function Overview() {
  const { tasks, genSummary } = useData();

  const expWins = tasks.filter((t) => t.score_gap > 0).length;
  const ties = tasks.filter((t) => t.score_gap === 0).length;
  const cheapPass = passAllRate(tasks.map((t) => t.cheap_score));
  const expPass = passAllRate(tasks.map((t) => t.expensive_score));

  const deepseek = genSummary?.models.find((m) =>
    m.model_id.includes("deepseek"),
  );

  return (
    <div className="space-y-8">
      <section>
        <h2 className="text-xl font-semibold text-white mb-1">Overview</h2>
        <p className="text-sm text-slate-400 max-w-3xl">
          Cost-aware contextual bandit routing for code generation on 427
          MBPP-sanitized tasks. Compare local Qwen2.5-Coder-7B / Qwen3.5-9B
          against OpenRouter API models with verifier-based rewards.
        </p>
      </section>

      <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <KpiCard label="Tasks" value="427" hint="MBPP sanitized, one gen each" />
        <KpiCard label="Arms" value="6" hint="2 local + 4 OpenRouter" />
        <KpiCard
          label="7B pass@all"
          value={pct(cheapPass)}
          hint="Qwen2.5-Coder-7B (default cheap)"
        />
        <KpiCard
          label="Qwen 3.7 Max"
          value={pct(expPass)}
          hint="Default expensive (qwen preset)"
        />
      </section>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <KpiCard
          label="Routing opportunity"
          value={`${expWins} tasks`}
          hint={`${ties} ties — expensive strictly wins on ${expWins} tasks`}
        />
        <KpiCard
          label="API spend (4 models)"
          value="~$6.88"
          hint="427 tasks × claude + deepseek + gpt + qwen"
        />
        <KpiCard
          label="DeepSeek pass@all"
          value={deepseek ? pct(deepseek.pass_all_rate) : "—"}
          hint="65.8% — see Audit for empty-code issue"
        />
      </section>

      <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5 space-y-3 text-sm text-slate-300">
        <h3 className="font-medium text-white">Key findings</h3>
        <ul className="list-disc pl-5 space-y-2">
          <li>
            Initial v0 pipeline showed ~7% pass for both arms; after extraction,
            prompting, and max_tokens fixes, locals reach 75–79% and Claude ~91%.
          </li>
          <li>
            Oracle at λ=0.5 achieves ~94% mean score while escalating on only
            ~13% of tasks — routing beats always-cheap and always-expensive.
          </li>
          <li>
            Qwen3.5-9B “slow collection” was runaway thinking + max_tokens fill,
            not GPU queue contention (fixed server + client caps).
          </li>
          <li>
            Cost rank ≠ quality rank: DeepSeek is cheapest API arm but
            underperforms local 7B on pass@all.
          </li>
        </ul>
      </section>
    </div>
  );
}
