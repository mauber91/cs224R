export type CheapArm = "7b" | "9b";
export type ExpensivePreset = "qwen" | "claude" | "gpt" | "deepseek";

export interface Manifest {
  built_at: string;
  task_count: number;
  lambda_values: number[];
  default_preset: ExpensivePreset;
  default_cheap_arm: CheapArm;
  models: Record<
    string,
    {
      display: string;
      role: string;
      preset?: string;
      price_in: number;
      price_out: number;
    }
  >;
  files: string[];
  deepseek_footnote: string;
}

export interface RoutingRow {
  task_id: number;
  split: string;
  prompt: string;
  expensive_model: string;
  expensive_code: string;
  expensive_score: number;
  expensive_cost_raw: number;
  expensive_prompt_tokens: number;
  expensive_completion_tokens: number;
  expensive_error: string;
  expensive_latency: number;
  expensive_tests_passed: number;
  expensive_tests_total: number;
  cheap_7b_model: string;
  cheap_7b_code: string;
  cheap_7b_score: number;
  cheap_7b_cost_raw: number;
  cheap_7b_prompt_tokens: number;
  cheap_7b_completion_tokens: number;
  cheap_7b_error: string;
  cheap_7b_latency: number;
  cheap_7b_tests_passed: number;
  cheap_7b_tests_total: number;
  cheap_9b_model: string;
  cheap_9b_code: string;
  cheap_9b_score: number;
  cheap_9b_cost_raw: number;
  cheap_9b_prompt_tokens: number;
  cheap_9b_completion_tokens: number;
  cheap_9b_error: string;
  cheap_9b_latency: number;
  cheap_9b_tests_passed: number;
  cheap_9b_tests_total: number;
}

export interface BinaryTask {
  task_id: number;
  split: string;
  prompt: string;
  cheap_score: number;
  expensive_score: number;
  cheap_cost_raw: number;
  expensive_cost_raw: number;
  cheap_cost_norm: number;
  expensive_cost_norm: number;
  cheap_code: string;
  expensive_code: string;
  cheap_9b_score?: number;
  cheap_9b_code?: string;
  score_gap: number;
  expensive_model: string;
  cheap_error?: string;
  expensive_error?: string;
}

export interface BaselineRow {
  policy: string;
  lambda: number;
  pass_rate: number;
  avg_cost_norm: number;
  avg_reward: number;
  expensive_call_rate: number;
  regret_to_oracle: number;
}

export interface GenerationsSummary {
  models: Array<{
    model_id: string;
    display: string;
    role: string;
    n_calls: number;
    pass_all_rate: number;
    empty_code_rate: number;
    empty_code_count: number;
    total_prompt_tokens?: number;
    total_completion_tokens?: number;
    total_cost_usd?: number;
    median_completion_tokens: number;
    max_completion_tokens: number;
    mean_latency_s: number;
    at_cap_2048_count: number;
  }>;
  rows: Array<{
    task_id: number;
    model_id: string;
    test_score: number;
    completion_tokens: number;
    code_empty: boolean;
  }>;
  total_rows: number;
}

export interface PolicyMetrics {
  pass_rate: number;
  avg_cost_norm: number;
  avg_reward: number;
  expensive_call_rate: number;
  regret_to_oracle: number;
}

export const ACTION_CHEAP = 0;
export const ACTION_EXPENSIVE = 1;

export const POLICY_STYLES: Record<
  string,
  { color: string; symbol?: string }
> = {
  oracle: { color: "#2ca02c" },
  always_cheap: { color: "#1f77b4", symbol: "square" },
  always_expensive: { color: "#ff7f0e", symbol: "triangle-up" },
  prompt_length_heuristic: { color: "#9467bd", symbol: "diamond" },
  random_matched: { color: "#d62728", symbol: "x" },
};
