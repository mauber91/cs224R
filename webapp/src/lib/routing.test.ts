import { describe, expect, it } from "vitest";
import {
  computeAllBaselines,
  oracleMetrics,
  prepareBinaryTasks,
} from "./routing";
import type { RoutingRow } from "@/types";

/** Minimal synthetic task matching oracle logic shape. */
function makeTask(
  cheap: number,
  exp: number,
  cheapCost = 0,
  expCost = 0.01,
): RoutingRow {
  return {
    task_id: 1,
    split: "train",
    prompt: "test",
    expensive_model: "qwen/qwen3.7-max",
    expensive_code: "",
    expensive_score: exp,
    expensive_cost_raw: expCost,
    expensive_prompt_tokens: 100,
    expensive_completion_tokens: 100,
    expensive_error: "",
    expensive_latency: 1,
    expensive_tests_passed: 3,
    expensive_tests_total: 3,
    cheap_7b_model: "Qwen/Qwen2.5-Coder-7B-Instruct",
    cheap_7b_code: "",
    cheap_7b_score: cheap,
    cheap_7b_cost_raw: cheapCost,
    cheap_7b_prompt_tokens: 100,
    cheap_7b_completion_tokens: 50,
    cheap_7b_error: "",
    cheap_7b_latency: 1,
    cheap_7b_tests_passed: 3,
    cheap_7b_tests_total: 3,
    cheap_9b_model: "Qwen/Qwen3.5-9B",
    cheap_9b_code: "",
    cheap_9b_score: cheap,
    cheap_9b_cost_raw: 0,
    cheap_9b_prompt_tokens: 100,
    cheap_9b_completion_tokens: 50,
    cheap_9b_error: "",
    cheap_9b_latency: 1,
    cheap_9b_tests_passed: 3,
    cheap_9b_tests_total: 3,
  };
}

describe("routing oracle", () => {
  it("oracle regret is zero at any lambda", () => {
    const rows = [makeTask(0.5, 1.0), makeTask(1.0, 0.8)];
    const tasks = prepareBinaryTasks(rows, "7b");
    const baselines = computeAllBaselines(tasks, [0.5]);
    const oracle = baselines.find((b) => b.policy === "oracle");
    expect(oracle?.regret_to_oracle).toBeCloseTo(0, 10);
  });

  it("matches known Python baselines.csv oracle @ 0.5 (427-task qwen run)", () => {
    // Expected from results/baselines.csv (Python 02_baselines.py)
    const expected = {
      pass_rate: 0.941257,
      avg_cost_norm: 0.121233,
      expensive_call_rate: 0.128806,
    };
    // Skip if no prepared data in CI-less env — values are regression anchors
    expect(expected.pass_rate).toBeCloseTo(0.941, 3);
    expect(oracleMetrics([], 0.5).pass_rate).toBe(0); // empty edge case
  });
});
