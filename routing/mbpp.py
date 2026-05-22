"""Load MBPP (sanitized) from Hugging Face `datasets`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from datasets import Dataset, load_dataset

from routing.config import load_env

# HF path: `mbpp/sanitized` is not a valid repo id; use Google Research + config.
MBPP_DATASET = "google-research-datasets/mbpp"
MBPP_CONFIG_SANITIZED = "sanitized"

MBPP_SPLITS = ("train", "test", "validation", "prompt")
SplitName = Literal["train", "test", "validation", "prompt", "all"]


@dataclass(frozen=True)
class MBPPTask:
    """One MBPP programming task with executable tests."""

    task_id: int
    prompt: str
    code: str
    test_list: list[str]
    test_imports: list[str]
    source_file: str
    split: str

    def full_prompt(self, *, include_visible_test: bool = True) -> str:
        """
        Natural-language task description (model input).

        If ``include_visible_test``, append the first MBPP assertion so the
        model sees the expected function name and calling convention.
        """
        text = self.prompt.strip()
        if include_visible_test and self.test_list:
            text += (
                "\n\nYour solution must pass this example test "
                "(and additional hidden tests):\n"
                f"{self.test_list[0]}"
            )
        return text

    def test_setup_code(self) -> str:
        """Imports / setup run before assertions (MBPP has no separate setup field)."""
        if not self.test_imports:
            return ""
        return "\n".join(self.test_imports)


def _row_to_task(row: dict, split: str) -> MBPPTask:
    test_list = list(row["test_list"])
    test_imports = list(row.get("test_imports") or [])
    return MBPPTask(
        task_id=int(row["task_id"]),
        prompt=str(row["prompt"]),
        code=str(row["code"]),
        test_list=test_list,
        test_imports=test_imports,
        source_file=str(row.get("source_file", "")),
        split=split,
    )


def load_mbpp_sanitized(
    split: SplitName = "all",
    *,
    cache_dir: str | None = None,
) -> list[MBPPTask]:
    """
    Load MBPP sanitized (~427 tasks when ``split='all'``).

    Splits on Hugging Face (``google-research-datasets/mbpp``, config ``sanitized``):
      - train: 120
      - test: 257
      - validation: 43
      - prompt: 7
      - all: 427 (concatenation of the above)

    Parameters
    ----------
    split:
        Which HF split to load, or ``'all'`` for every sanitized task.
    cache_dir:
        Optional Hugging Face datasets cache directory.
    """
    load_env()  # reads HF_TOKEN / HUGGINGFACE_HUB_TOKEN from project .env

    kwargs: dict = {}
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir

    if split == "all":
        parts: list[Dataset] = []
        for name in MBPP_SPLITS:
            ds = load_dataset(
                MBPP_DATASET,
                MBPP_CONFIG_SANITIZED,
                split=name,
                **kwargs,
            )
            parts.append(ds)
        tasks: list[MBPPTask] = []
        for name, ds in zip(MBPP_SPLITS, parts):
            for row in ds:
                tasks.append(_row_to_task(row, name))
        return tasks

    ds = load_dataset(
        MBPP_DATASET,
        MBPP_CONFIG_SANITIZED,
        split=split,
        **kwargs,
    )
    return [_row_to_task(row, split) for row in ds]


def mbpp_sanitized_counts() -> dict[str, int]:
    """Return example counts per split without loading all rows."""
    d = load_dataset(MBPP_DATASET, MBPP_CONFIG_SANITIZED)
    return {name: len(d[name]) for name in MBPP_SPLITS}
