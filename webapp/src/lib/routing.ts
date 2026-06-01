import type { BinaryTask, CheapArm, PolicyMetrics, RoutingRow } from "@/types";
import { ACTION_CHEAP, ACTION_EXPENSIVE } from "@/types";
import { num } from "./parseCsv";

export function reward(score: number, costNorm: number, lam: number): number {
  return score - lam * costNorm;
}

export function oracleAction(
  cheapScore: number,
  cheapCostNorm: number,
  expScore: number,
  expCostNorm: number,
  lam: number,
): number {
  const rCheap = reward(cheapScore, cheapCostNorm, lam);
  const rExp = reward(expScore, expCostNorm, lam);
  return rExp > rCheap ? ACTION_EXPENSIVE : ACTION_CHEAP;
}

export function normalizeCosts(
  tasks: BinaryTask[],
): BinaryTask[] {
  const expMean =
    tasks.reduce((s, t) => s + t.expensive_cost_raw, 0) / (tasks.length || 1);
  const scale = expMean > 0 ? expMean : 1;
  return tasks.map((t) => ({
    ...t,
    cheap_cost_norm: t.cheap_cost_raw / scale,
    expensive_cost_norm: t.expensive_cost_raw / scale,
  }));
}

export function oracleRewardRow(task: BinaryTask, lam: number): number {
  return Math.max(
    reward(task.cheap_score, task.cheap_cost_norm, lam),
    reward(task.expensive_score, task.expensive_cost_norm, lam),
  );
}

export function evaluatePolicyAtLambda(
  tasks: BinaryTask[],
  lam: number,
  choose: (t: BinaryTask) => number,
): PolicyMetrics {
  let passSum = 0;
  let costSum = 0;
  let rewardSum = 0;
  let oracleSum = 0;
  let expCalls = 0;

  for (const t of tasks) {
    const action = choose(t);
    const score =
      action === ACTION_EXPENSIVE ? t.expensive_score : t.cheap_score;
    const cost =
      action === ACTION_EXPENSIVE ? t.expensive_cost_norm : t.cheap_cost_norm;
    passSum += score;
    costSum += cost;
    rewardSum += reward(score, cost, lam);
    oracleSum += oracleRewardRow(t, lam);
    if (action === ACTION_EXPENSIVE) expCalls += 1;
  }

  const n = tasks.length || 1;
  return {
    pass_rate: passSum / n,
    avg_cost_norm: costSum / n,
    avg_reward: rewardSum / n,
    expensive_call_rate: expCalls / n,
    regret_to_oracle: (oracleSum - rewardSum) / n,
  };
}

export function oracleMetrics(tasks: BinaryTask[], lam: number): PolicyMetrics {
  return evaluatePolicyAtLambda(tasks, lam, (t) =>
    oracleAction(
      t.cheap_score,
      t.cheap_cost_norm,
      t.expensive_score,
      t.expensive_cost_norm,
      lam,
    ),
  );
}

export function alwaysCheap(_t: BinaryTask): number {
  return ACTION_CHEAP;
}

export function alwaysExpensive(_t: BinaryTask): number {
  return ACTION_EXPENSIVE;
}

export function promptLengthHeuristic(
  t: BinaryTask,
  medianLen: number,
): number {
  return t.prompt.length > medianLen ? ACTION_EXPENSIVE : ACTION_CHEAP;
}

export function randomMatched(
  _t: BinaryTask,
  pExpensive: number,
  rng: () => number,
): number {
  return rng() < pExpensive ? ACTION_EXPENSIVE : ACTION_CHEAP;
}

/** Seeded RNG for reproducible random_matched (matches Python seed=42 concept). */
export function mulberry32(seed: number): () => number {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function computeAllBaselines(
  tasks: BinaryTask[],
  lambdaValues: number[],
): Array<{ policy: string; lambda: number } & PolicyMetrics> {
  const medianLen =
    tasks.map((t) => t.prompt.length).sort((a, b) => a - b)[
      Math.floor(tasks.length / 2)
    ] ?? 0;
  const rng = mulberry32(42);
  const records: Array<{ policy: string; lambda: number } & PolicyMetrics> = [];

  for (const lam of lambdaValues) {
    const om = oracleMetrics(tasks, lam);
    records.push({ policy: "oracle", lambda: lam, ...om });

    records.push({
      policy: "always_cheap",
      lambda: lam,
      ...evaluatePolicyAtLambda(tasks, lam, alwaysCheap),
    });
    records.push({
      policy: "always_expensive",
      lambda: lam,
      ...evaluatePolicyAtLambda(tasks, lam, alwaysExpensive),
    });

    const oracleRate = om.expensive_call_rate;
    records.push({
      policy: "random_matched",
      lambda: lam,
      ...evaluatePolicyAtLambda(tasks, lam, (t) =>
        randomMatched(t, oracleRate, rng),
      ),
    });
    records.push({
      policy: "prompt_length_heuristic",
      lambda: lam,
      ...evaluatePolicyAtLambda(tasks, lam, (t) =>
        promptLengthHeuristic(t, medianLen),
      ),
    });
  }
  return records;
}

const PRICE_BY_MODEL: Record<string, { in: number; out: number }> = {
  "Qwen/Qwen2.5-Coder-7B-Instruct": { in: 0, out: 0 },
  "Qwen/Qwen3.5-9B": { in: 0, out: 0 },
  "anthropic/claude-sonnet-4.6": { in: 3, out: 15 },
  "openai/gpt-5.3-codex": { in: 1.75, out: 14 },
  "deepseek/deepseek-v4-pro": { in: 0.435, out: 0.87 },
  "qwen/qwen3.7-max": { in: 2.5, out: 7.5 },
};

function tokenCostUsd(
  modelId: string,
  promptTokens: number,
  completionTokens: number,
): number {
  const p = PRICE_BY_MODEL[modelId] ?? { in: 0, out: 0 };
  return (promptTokens * p.in + completionTokens * p.out) / 1_000_000;
}

export function routingRowToBinary(
  row: RoutingRow,
  cheapArm: CheapArm,
): BinaryTask {
  const prefix = cheapArm === "7b" ? "cheap_7b" : "cheap_9b";
  const cheapScore = num(row[`${prefix}_score` as keyof RoutingRow]);
  const cheapPt = num(row[`${prefix}_prompt_tokens` as keyof RoutingRow]);
  const cheapCt = num(row[`${prefix}_completion_tokens` as keyof RoutingRow]);
  const cheapModel = String(row[`${prefix}_model` as keyof RoutingRow] ?? "");
  const expPt = num(row.expensive_prompt_tokens);
  const expCt = num(row.expensive_completion_tokens);
  const expModel = String(row.expensive_model ?? "");

  let cheapCost = num(row[`${prefix}_cost_raw` as keyof RoutingRow]);
  if (cheapCost <= 0) cheapCost = tokenCostUsd(cheapModel, cheapPt, cheapCt);
  let expCost = num(row.expensive_cost_raw);
  if (expCost <= 0) expCost = tokenCostUsd(expModel, expPt, expCt);

  const expScore = num(row.expensive_score);
  const cheapScore7b = num(row.cheap_7b_score);

  return {
    task_id: num(row.task_id),
    split: String(row.split ?? ""),
    prompt: String(row.prompt ?? ""),
    cheap_score: cheapScore,
    expensive_score: expScore,
    cheap_cost_raw: cheapCost,
    expensive_cost_raw: expCost,
    cheap_cost_norm: 0,
    expensive_cost_norm: 0,
    cheap_code: String(row[`${prefix}_code` as keyof RoutingRow] ?? ""),
    expensive_code: String(row.expensive_code ?? ""),
    cheap_9b_score: cheapScore7b,
    cheap_9b_code: String(row.cheap_9b_code ?? ""),
    score_gap: expScore - cheapScore,
    expensive_model: expModel,
    cheap_error: String(row[`${prefix}_error` as keyof RoutingRow] ?? ""),
    expensive_error: String(row.expensive_error ?? ""),
  };
}

export function prepareBinaryTasks(
  rows: RoutingRow[],
  cheapArm: CheapArm,
): BinaryTask[] {
  return normalizeCosts(rows.map((r) => routingRowToBinary(r, cheapArm)));
}

export function passAllRate(scores: number[]): number {
  if (!scores.length) return 0;
  return scores.filter((s) => s >= 1 - 1e-9).length / scores.length;
}
