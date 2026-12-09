import re
from typing import Any

import verifiers as vf
from datasets import Dataset, load_dataset

from prime_rl.adversarial.environments.base import GeneratorEnv, make_example
from prime_rl.adversarial.environments.judge import BinaryJudgeEnv
from prime_rl.adversarial.utils import split_think


def sft_examples(data_dir: str, split: str, num_examples: int, max_chars: int, seed: int) -> list[dict[str, Any]]:
    """A seeded sample of a deslop-training SFT split (<data_dir>/<split>.parquet): the user prompt is the question
    and the original text the reference. Examples longer than max_chars (prompt plus reference) are left out."""
    rows = load_dataset("parquet", data_files=f"{data_dir}/{split}.parquet", split="train").shuffle(seed=seed)
    examples = []
    for row in rows:
        question, answer = row["prompt"][0]["content"], row["completion"][0]["content"]
        if len(question) + len(answer) <= max_chars:
            examples.append(make_example(len(examples), question, answer))
            if len(examples) == num_examples:
                break
    return examples


class DeslopGeneratorEnv(GeneratorEnv):
    """Write a paragraph or a section from its deslop-training SFT prompt (style, preceding context, structure and
    facts). The generator starts from the SFT model, which writes plain text, so the candidate is the reply itself
    rather than an <answer> block."""

    judge_task_label = "Writing task"
    judge_candidate_label = "Candidate text"

    def __init__(
        self,
        data_dir: str,
        num_examples: int = 20_000,
        max_chars: int = 24_000,
        seed: int = 0,
        require_reasoning: bool = False,
        **_: Any,
    ):
        super().__init__(
            dataset=Dataset.from_list(sft_examples(data_dir, "train", num_examples, max_chars, seed)),
            eval_dataset=Dataset.from_list(sft_examples(data_dir, "validation", 128, max_chars, seed)),
            require_reasoning=require_reasoning,
        )

    def adversarial_question(self, example: dict[str, Any]) -> str:
        """The task as the judge sees it: the generator's prompt without its <context> block. The instruction, structure
        and facts stay, so the judge can still catch made-up or missing content, and its input is about half as long."""
        return re.sub(r"<context>.*?</context>\s*", "", super().adversarial_question(example), flags=re.DOTALL)

    def adversarial_candidate_answer(self, completion: Any) -> str | None:
        if not self.reasoning_ok(completion):
            return None
        _, text = split_think(completion)
        return text.strip() or None


def load_deslop_environment(kind: str = "generator", **kwargs: Any) -> vf.Environment:
    if kind == "generator":
        return DeslopGeneratorEnv(**kwargs)
    if kind == "judge":
        return BinaryJudgeEnv(**kwargs)
    raise ValueError("deslop adversarial env kind must be generator or judge.")
