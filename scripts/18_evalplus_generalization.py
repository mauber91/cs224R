#!/usr/bin/env python3
"""Run EvalPlus/HumanEval+ generation, scoring, and routing baselines."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evalplus.data import (
    get_human_eval_plus,
    get_human_eval_plus_hash,
    get_mbpp_plus,
    get_mbpp_plus_hash,
)
from evalplus.evaluate import (
    MBPP_OUTPUT_NOT_NONE_TASKS,
    PASS,
    check_correctness,
    get_groundtruth,
)
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from routing.config import OPENROUTER_BASE_URL, get_env, load_env, require_env
from routing.models import (
    CODE_SYSTEM_PROMPT,
    _ANY_BLOCK_RE,
    _CODE_BLOCK_RE,
    _OPEN_FENCE_RE,
    OpenAICompatibleModelClient,
    extract_code,
)
from routing.openrouter_presets import resolve_expensive_model_id
from routing.token_usage import estimate_cost_usd


DEFAULT_CHEAP_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_STRONG_MODEL = "Qwen/Qwen2.5-Coder-14B-Instruct"
DEFAULT_OPENROUTER_STRONG_MODEL = "anthropic/claude-sonnet-4.6"
DEFAULT_LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=("humaneval", "mbpp"), default=["humaneval", "mbpp"])
    p.add_argument("--cheap-model", default=DEFAULT_CHEAP_MODEL)
    p.add_argument("--strong-model", default=DEFAULT_STRONG_MODEL)
    p.add_argument("--strong-backend", choices=("transformers", "openrouter"), default="transformers")
    p.add_argument("--strong-openrouter-preset", default=None)
    p.add_argument("--strong-openrouter-model", default=None)
    p.add_argument("--cheap-records-dir", type=Path)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--strong-max-tokens", type=int)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int)
    p.add_argument("--lambda", dest="lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS))
    p.add_argument("--skip-generation", action="store_true")
    p.add_argument("--canonical-smoke", action="store_true")
    args = p.parse_args()

    if args.canonical_smoke:
        run_canonical_smoke(args.datasets, limit=args.limit or 2)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    strong_model = args.strong_model
    if args.strong_backend == "openrouter":
        load_env()
        strong_model = resolve_expensive_model_id(
            preset=args.strong_openrouter_preset,
            model=args.strong_openrouter_model or DEFAULT_OPENROUTER_STRONG_MODEL,
        )
    manifest = {
        "cheap_model": args.cheap_model,
        "strong_model": strong_model,
        "strong_backend": args.strong_backend,
        "datasets": args.datasets,
        "max_new_tokens": args.max_new_tokens,
        "strong_max_tokens": args.strong_max_tokens or args.max_new_tokens,
        "temperature": args.temperature,
        "limit": args.limit,
        "lambdas": args.lambdas,
        "cheap_records_dir": str(args.cheap_records_dir) if args.cheap_records_dir else None,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    records: list[dict] = []
    for dataset in args.datasets:
        problems = load_evalplus_problems(dataset, limit=args.limit)
        expected = load_expected_outputs(dataset, problems)
        dataset_dir = args.output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        cheap_output_path = dataset_dir / "cheap_scored.jsonl"
        if args.cheap_records_dir:
            source = args.cheap_records_dir / dataset / "cheap_scored.jsonl"
            if source.exists() and not cheap_output_path.exists():
                shutil.copyfile(source, cheap_output_path)

        cheap_records = run_or_load_model_records(
            dataset=dataset,
            problems=problems,
            expected=expected,
            model_id=args.cheap_model,
            role="cheap",
            output_path=cheap_output_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            skip_generation=args.skip_generation,
            backend="transformers",
        )
        strong_records = run_or_load_model_records(
            dataset=dataset,
            problems=problems,
            expected=expected,
            model_id=strong_model,
            role="strong",
            output_path=dataset_dir / "strong_scored.jsonl",
            max_new_tokens=args.strong_max_tokens or args.max_new_tokens,
            temperature=args.temperature,
            skip_generation=args.skip_generation,
            backend=args.strong_backend,
        )
        rows = routing_rows(dataset, cheap_records, strong_records)
        pd.DataFrame(rows).to_csv(dataset_dir / "routing_rows.csv", index=False)
        records.extend(evaluate_routing_baselines(dataset, rows, args.lambdas))

    summary = pd.DataFrame(records)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


def load_evalplus_problems(dataset: str, *, limit: int | None) -> dict[str, dict]:
    if dataset == "humaneval":
        problems = get_human_eval_plus()
    elif dataset == "mbpp":
        problems = get_mbpp_plus()
    else:
        raise ValueError(dataset)
    items = list(problems.items())
    if limit is not None:
        items = items[:limit]
    return dict(items)


def run_canonical_smoke(datasets: list[str], *, limit: int) -> None:
    for dataset in datasets:
        problems = load_evalplus_problems(dataset, limit=limit)
        expected = load_expected_outputs(dataset, problems)
        passed = 0
        for task_id, problem in problems.items():
            if dataset == "humaneval":
                solution = problem["prompt"] + problem["canonical_solution"]
            else:
                solution = problem["canonical_solution"]
            score = score_solution(dataset, problem, solution, expected[task_id])
            print(dataset, task_id, score["base_status"], score["plus_status"])
            passed += int(score["base_score"] == 1.0 and score["plus_score"] == 1.0)
        if passed != len(problems):
            raise SystemExit(f"{dataset}: canonical smoke passed {passed}/{len(problems)}")
    print("canonical evalplus smoke ok")


def load_expected_outputs(dataset: str, problems: dict[str, dict]) -> dict[str, dict]:
    if dataset == "humaneval":
        return get_groundtruth(problems, get_human_eval_plus_hash(), [])
    if dataset == "mbpp":
        return get_groundtruth(problems, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS)
    raise ValueError(dataset)


def run_or_load_model_records(
    *,
    dataset: str,
    problems: dict[str, dict],
    expected: dict[str, dict],
    model_id: str,
    role: str,
    output_path: Path,
    max_new_tokens: int,
    temperature: float,
    skip_generation: bool,
    backend: str,
) -> list[dict]:
    existing = load_jsonl_by_task(output_path)
    missing = [task_id for task_id in problems if task_id not in existing]
    if skip_generation and missing:
        raise RuntimeError(f"{output_path} is missing {len(missing)} tasks")

    if missing:
        if backend == "transformers":
            generator = TransformersCodeGenerator(model_id)
        elif backend == "openrouter":
            generator = OpenRouterCodeGenerator(model_id)
        else:
            raise ValueError(backend)
        for task_id in tqdm(missing, desc=f"{dataset}:{role}:{model_id}"):
            problem = problems[task_id]
            gen = generator.generate(
                prompt=prompt_for_problem(dataset, problem),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            solution = build_solution(dataset, problem, gen["code"], gen["code_preserve"])
            score = score_solution(dataset, problem, solution, expected[task_id])
            record = {
                "dataset": dataset,
                "task_id": task_id,
                "role": role,
                "model_id": model_id,
                **gen,
                "solution": solution,
                **score,
            }
            append_jsonl(output_path, record)
            existing[task_id] = record
        generator.close()
    return [existing[task_id] for task_id in problems]


class TransformersCodeGenerator:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def generate(
        self,
        *,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> dict:
        messages = [
            {"role": "system", "content": CODE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(text, return_tensors="pt")
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        do_sample = temperature > 0
        t0 = time.perf_counter()
        generate_kwargs = {
            **encoded,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
        with torch.inference_mode():
            output = self.model.generate(**generate_kwargs)
        latency = time.perf_counter() - t0
        prompt_tokens = int(encoded["input_ids"].shape[1])
        generated = output[0, prompt_tokens:]
        raw = self.tokenizer.decode(generated, skip_special_tokens=True)
        completion_tokens = int(generated.shape[0])
        finish_reason = "length"
        if generated.numel() and int(generated[-1].item()) == int(self.tokenizer.eos_token_id):
            finish_reason = "stop"
        return {
            "raw_text": raw,
            "code": extract_code(raw),
            "code_preserve": extract_code_preserve(raw),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_raw": 0.0,
            "latency_s": latency,
            "finish_reason": finish_reason,
        }

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class OpenRouterCodeGenerator:
    def __init__(self, model_id: str) -> None:
        load_env()
        self.model_id = model_id
        self.client = OpenAICompatibleModelClient(
            base_url=get_env("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL) or OPENROUTER_BASE_URL,
            api_key=require_env("OPENROUTER_API_KEY"),
            model=model_id,
        )

    def generate(
        self,
        *,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> dict:
        gen = self.client.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_new_tokens,
            system=CODE_SYSTEM_PROMPT,
        )
        cost = estimate_cost_usd(
            gen.model_id,
            gen.prompt_tokens,
            gen.completion_tokens,
        )
        return {
            "raw_text": gen.raw_text,
            "code": gen.code,
            "code_preserve": extract_code_preserve(gen.raw_text),
            "prompt_tokens": gen.prompt_tokens,
            "completion_tokens": gen.completion_tokens,
            "cost_raw": float(cost or 0.0),
            "latency_s": gen.latency_s,
            "finish_reason": gen.finish_reason,
        }

    def close(self) -> None:
        return None


def prompt_for_problem(dataset: str, problem: dict) -> str:
    if dataset == "humaneval":
        return (
            "Complete the following Python function. Return only valid Python code.\n\n"
            + problem["prompt"]
        )
    if dataset == "mbpp":
        return (
            "Write the Python function requested below. Return only valid Python code.\n\n"
            + problem["prompt"]
        )
    raise ValueError(dataset)


def extract_code_preserve(raw_text: str) -> str:
    """Extract code while preserving leading indentation inside code blocks."""
    text = raw_text.strip("\n")
    m = _CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip("\n")
    m = _ANY_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip("\n")
    if "```" in text:
        text = _OPEN_FENCE_RE.sub("", text, count=1)
        if "```" in text:
            text = text.split("```", 1)[0]
        return text.strip("\n")
    return text.strip("\n")


def build_solution(dataset: str, problem: dict, code: str, code_preserve: str | None = None) -> str:
    code = code.strip()
    entry = problem["entry_point"]
    if f"def {entry}" in code:
        return code
    if dataset == "humaneval":
        body = (code_preserve or code).strip("\n")
        return problem["prompt"].rstrip() + "\n" + indent_completion_body(body) + "\n"
    return code + "\n"


def indent_completion_body(code: str) -> str:
    """Indent HumanEval body-only completions after `prompt`."""
    lines = code.splitlines()
    first = next((line for line in lines if line.strip()), "")
    if first.startswith((" ", "\t")):
        return code
    return "\n".join(("    " + line) if line.strip() else line for line in lines)


def score_solution(
    dataset: str,
    problem: dict,
    solution: str,
    expected: dict,
) -> dict:
    try:
        result = check_correctness(
            dataset,
            0,
            problem,
            solution,
            expected,
            base_only=False,
            fast_check=True,
        )
        base_status = result["base"][0]
        plus_status = result["plus"][0]
    except Exception as exc:  # EvalPlus usually catches execution failures; keep records robust.
        base_status = f"exception:{type(exc).__name__}"
        plus_status = f"exception:{type(exc).__name__}"
    base_pass = base_status == PASS
    official_plus_pass = base_status == PASS and plus_status == PASS
    return {
        "base_status": base_status,
        "plus_status": plus_status,
        "base_score": float(base_pass),
        "plus_score": float(official_plus_pass),
    }


def routing_rows(dataset: str, cheap: list[dict], strong: list[dict]) -> list[dict]:
    strong_by_task = {row["task_id"]: row for row in strong}
    mean_strong_latency = float(np.mean([max(row["latency_s"], 1e-9) for row in strong]))
    strong_costs = [float(row.get("cost_raw") or 0.0) for row in strong]
    use_dollar_cost = any(cost > 0.0 for cost in strong_costs)
    mean_strong_cost = float(np.mean([max(cost, 1e-12) for cost in strong_costs]))
    rows = []
    for c in cheap:
        s = strong_by_task[c["task_id"]]
        if use_dollar_cost:
            cheap_cost_norm = float(c.get("cost_raw") or 0.0) / mean_strong_cost
            strong_cost_norm = float(s.get("cost_raw") or 0.0) / mean_strong_cost
        else:
            cheap_cost_norm = c["latency_s"] / mean_strong_latency
            strong_cost_norm = s["latency_s"] / mean_strong_latency
        rows.append(
            {
                "dataset": dataset,
                "task_id": c["task_id"],
                "cheap_model": c["model_id"],
                "strong_model": s["model_id"],
                "cheap_base_score": c["base_score"],
                "cheap_plus_score": c["plus_score"],
                "strong_base_score": s["base_score"],
                "strong_plus_score": s["plus_score"],
                "cheap_cost_norm": cheap_cost_norm,
                "strong_cost_norm": strong_cost_norm,
                "cheap_cost_raw": float(c.get("cost_raw") or 0.0),
                "strong_cost_raw": float(s.get("cost_raw") or 0.0),
                "cost_basis": "usd" if use_dollar_cost else "latency",
                "cheap_latency_s": c["latency_s"],
                "strong_latency_s": s["latency_s"],
                "cheap_finish_reason": c["finish_reason"],
                "strong_finish_reason": s["finish_reason"],
                "cheap_completion_tokens": c["completion_tokens"],
                "strong_completion_tokens": s["completion_tokens"],
                "cheap_base_status": c["base_status"],
                "cheap_plus_status": c["plus_status"],
                "strong_base_status": s["base_status"],
                "strong_plus_status": s["plus_status"],
            }
        )
    return rows


def evaluate_routing_baselines(dataset: str, rows: list[dict], lambdas: Iterable[float]) -> list[dict]:
    out = []
    for lam in lambdas:
        for policy in ("always_cheap", "always_strong", "cheap_then_escalate", "oracle_sequential"):
            scores = []
            costs = []
            escalations = []
            for row in rows:
                cheap_score = float(row["cheap_plus_score"])
                strong_score = float(row["strong_plus_score"])
                cheap_cost = float(row["cheap_cost_norm"])
                strong_cost = float(row["strong_cost_norm"])
                if policy == "always_cheap":
                    score, cost, escalate = cheap_score, cheap_cost, False
                elif policy == "always_strong":
                    score, cost, escalate = strong_score, strong_cost, True
                elif policy == "cheap_then_escalate":
                    escalate = float(row["cheap_base_score"]) < 1.0
                    score = strong_score if escalate else cheap_score
                    cost = cheap_cost + (strong_cost if escalate else 0.0)
                elif policy == "oracle_sequential":
                    accept_reward = cheap_score - lam * cheap_cost
                    escalate_reward = strong_score - lam * (cheap_cost + strong_cost)
                    escalate = escalate_reward > accept_reward
                    score = strong_score if escalate else cheap_score
                    cost = cheap_cost + (strong_cost if escalate else 0.0)
                else:
                    raise ValueError(policy)
                scores.append(score)
                costs.append(cost)
                escalations.append(float(escalate))
            reward = np.array(scores, dtype=float) - lam * np.array(costs, dtype=float)
            out.append(
                {
                    "dataset": dataset,
                    "lambda": float(lam),
                    "policy": policy,
                    "n_tasks": len(rows),
                    "avg_score": float(np.mean(scores)),
                    "avg_cost_norm": float(np.mean(costs)),
                    "avg_reward": float(np.mean(reward)),
                    "escalation_rate": float(np.mean(escalations)),
                }
            )
    return out


def load_jsonl_by_task(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["task_id"]] = row
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
