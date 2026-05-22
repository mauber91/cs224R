#!/usr/bin/env python3
"""Smoke test: connectivity to cheap (DGX) and/or expensive (OpenRouter) APIs."""

import argparse
import sys

from routing.config import load_config, load_env
from routing.models import (
    cheap_client_from_config,
    cheap_client_with_fallback,
    expensive_client_from_config,
    mid_client_with_fallback,
)
from routing.openrouter_presets import add_expensive_model_arguments, print_expensive_presets


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cheap", action="store_true", help="Test DGX :8000 (Qwen2.5-Coder-7B)")
    p.add_argument("--mid", action="store_true", help="Test DGX :8001 (Qwen3.5-9B)")
    p.add_argument("--expensive", action="store_true", help="Test OpenRouter expensive model")
    p.add_argument("--base-url", type=str, default=None, help="Override cheap base URL")
    p.add_argument("--fallback", action="store_true", help="Try gx10 then IP fallback")
    add_expensive_model_arguments(p)
    args = p.parse_args()

    load_env()

    if args.list_expensive_presets:
        print_expensive_presets()
        sys.exit(0)

    if not args.cheap and not args.mid and not args.expensive:
        args.cheap = True
        args.mid = True
        args.expensive = True

    cfg = load_config(
        require_openrouter=False,
        expensive_preset=args.expensive_preset,
        expensive_model=args.expensive_model,
    )

    if args.cheap:
        try:
            if args.fallback:
                client = cheap_client_with_fallback()
            elif args.base_url:
                from routing.config import CheapModelConfig

                client = cheap_client_from_config(
                    CheapModelConfig(
                        base_url=args.base_url,
                        model=cfg.cheap.model,
                        api_key=cfg.cheap.api_key,
                    )
                )
            else:
                client = cheap_client_from_config(cfg.cheap)
            ids = client.check_connectivity()
            print(f"cheap OK: {len(ids)} models (e.g. {ids[:3]})")
            gen = client.generate("Write a function that returns 1.", max_tokens=64)
            print(f"cheap sample code ({len(gen.code)} chars): {gen.code[:80]!r}...")
        except Exception as e:
            print(f"cheap FAILED: {e}", file=sys.stderr)
            raise

    if args.mid:
        try:
            client = mid_client_with_fallback()
            ids = client.check_connectivity()
            print(f"mid OK (:8001): {len(ids)} models (e.g. {ids[:3]})")
            gen = client.generate("Write a function that returns 2.", max_tokens=64)
            print(f"mid sample code ({len(gen.code)} chars): {gen.code[:80]!r}...")
        except Exception as e:
            print(f"mid FAILED: {e}", file=sys.stderr)
            raise

    if args.expensive:
        try:
            cfg_full = load_config(
                require_openrouter=True,
                expensive_preset=args.expensive_preset,
                expensive_model=args.expensive_model,
            )
            print(f"expensive model: {cfg_full.expensive.model}")
            client = expensive_client_from_config(cfg_full.expensive)
            client.check_connectivity()
            gen = client.generate(
                "Write a python function that returns the sum of a list.",
                max_tokens=128,
            )
            print(f"expensive OK, code ({len(gen.code)} chars): {gen.code[:100]!r}...")
        except Exception as e:
            print(f"expensive FAILED: {e}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
