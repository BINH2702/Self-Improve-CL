import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import Trainer, TrainingArguments, default_data_collator


@dataclass
class TeacherStarConfig:
    enabled: bool = False
    num_iterations: int = 1
    max_examples: int = 2048
    generation_batch_size: int = 4
    train_batch_size: int = 2
    train_epochs: float = 1.0
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_prompt_length: int = 1024
    max_new_tokens: int = 512
    max_sequence_length: int = 2048
    temperature: float = 0.0
    rationalize_failures: bool = True
    seed: int = 42


_ACTION_RE = re.compile(r"Action:\s*(\w+)")
_ACTION_INPUT_RE = re.compile(r"Action Input:\s*({.*?})", re.DOTALL)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _extract_actions(text: str) -> list[str]:
    return _ACTION_RE.findall(text or "")


def _extract_action_inputs(text: str) -> dict[str, Any]:
    json_blocks = _ACTION_INPUT_RE.findall(text or "")
    combined: dict[str, Any] = {}
    for block in json_blocks:
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                combined.update(parsed)
        except json.JSONDecodeError:
            continue
    return combined


def _tooluse_is_correct(response: str, golden_answer: list[dict[str, str]]) -> bool:
    pred_actions = _extract_actions(response)
    pred_inputs = _extract_action_inputs(response)

    gt_actions = [item.get("Action", "") for item in golden_answer]
    gt_inputs: dict[str, Any] = {}
    for item in golden_answer:
        try:
            gt_inputs.update(json.loads(item.get("Action_Input", "{}")))
        except Exception:
            continue

    return Counter(pred_actions) == Counter(gt_actions) and pred_inputs == gt_inputs


def _extract_xml_answer(text: str) -> str:
    match = _ANSWER_TAG_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return ""


def _science_is_correct(response: str, gold_text: str) -> bool:
    pred_answer = _extract_xml_answer(response)
    gold_answer = _extract_xml_answer(gold_text)

    pred_norm = _normalize_text(pred_answer if pred_answer else response)
    gold_norm = _normalize_text(gold_answer if gold_answer else gold_text)

    if not gold_norm:
        return False
    if pred_norm == gold_norm:
        return True
    if pred_answer and gold_answer:
        return _normalize_text(pred_answer).endswith(_normalize_text(gold_answer))
    return False


def _prepare_examples(raw_dataset: Dataset, dataset_name: str, max_examples: int, seed: int) -> list[dict[str, Any]]:
    if len(raw_dataset) == 0:
        return []

    workset = raw_dataset
    if max_examples > 0 and len(workset) > max_examples:
        workset = workset.shuffle(seed=seed).select(range(max_examples))

    examples: list[dict[str, Any]] = []
    for item in workset:
        if dataset_name == "tooluse":
            examples.append(
                {
                    "prompt_messages": [{"role": "user", "content": item["prompt"]}],
                    "golden_answer": item.get("golden_answer", []),
                    "gold_text": "\n".join(item.get("golden_response", [])),
                }
            )
        elif dataset_name == "science":
            examples.append(
                {
                    "prompt_messages": item["messages"],
                    "gold_text": item.get("output_text", ""),
                }
            )
        else:
            raise ValueError(f"Unsupported dataset for teacher STaR: {dataset_name}")
    return examples


def _generate_completions(
    model,
    tokenizer,
    prompt_messages_batch: list[list[dict[str, str]]],
    cfg: TeacherStarConfig,
    device: torch.device,
) -> list[str]:
    prompt_texts = [
        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for messages in prompt_messages_batch
    ]

    completions: list[str] = []
    do_sample = cfg.temperature > 0

    for start in range(0, len(prompt_texts), cfg.generation_batch_size):
        batch_texts = prompt_texts[start : start + cfg.generation_batch_size]
        tokenized = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.max_prompt_length,
            add_special_tokens=False,
        )
        tokenized = {k: v.to(device) for k, v in tokenized.items()}

        with torch.no_grad():
            generate_kwargs = dict(
                max_new_tokens=cfg.max_new_tokens,
                do_sample=do_sample,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if do_sample:
                generate_kwargs["temperature"] = cfg.temperature
            generated = model.generate(**tokenized, **generate_kwargs)

        prompt_len = tokenized["input_ids"].shape[1]
        for row in range(generated.shape[0]):
            completion_ids = generated[row, prompt_len:]
            completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
            completions.append(completion_text)

    return completions


def _verify_response(example: dict[str, Any], response: str, dataset_name: str) -> bool:
    if dataset_name == "tooluse":
        return _tooluse_is_correct(response, example["golden_answer"])
    if dataset_name == "science":
        return _science_is_correct(response, example["gold_text"])
    return False


def _build_rationalization_prompt(example: dict[str, Any], dataset_name: str) -> list[dict[str, str]]:
    original_prompt = example["prompt_messages"][-1]["content"]

    if dataset_name == "tooluse":
        correction = example.get("gold_text", "")
        content = (
            f"{original_prompt}\n\n"
            "Your previous response was incorrect.\n"
            "Here is a correct reference response:\n"
            f"{correction}\n\n"
            "Now provide a corrected response with concise reasoning."
        )
    elif dataset_name == "science":
        correction = example.get("gold_text", "")
        content = (
            f"{original_prompt}\n\n"
            "Your previous response was incorrect.\n"
            "Here is the expected answer:\n"
            f"{correction}\n\n"
            "Now provide a corrected response with reasoning."
        )
    else:
        raise ValueError(f"Unsupported dataset for teacher STaR rationalization: {dataset_name}")

    return [{"role": "user", "content": content}]


def _build_training_texts(tokenizer, accepted_records: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for record in accepted_records:
        messages = list(record["prompt_messages"]) + [{"role": "assistant", "content": record["accepted_response"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return texts


def _bf16_supported() -> bool:
    checker = getattr(torch.cuda, "is_bf16_supported", None)
    return bool(torch.cuda.is_available() and checker and checker())


def _finetune_teacher(model, tokenizer, train_texts: list[str], cfg: TeacherStarConfig, run_dir: Path):
    train_dataset = Dataset.from_dict({"text": train_texts})

    def tokenize_fn(batch: dict[str, list[str]]) -> dict[str, Any]:
        tokens = tokenizer(
            batch["text"],
            truncation=True,
            max_length=cfg.max_sequence_length,
            padding=False,
            add_special_tokens=False,
        )
        tokens["labels"] = [ids[:] for ids in tokens["input_ids"]]
        return tokens

    tokenized = train_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

    use_bf16 = _bf16_supported()
    use_fp16 = bool(torch.cuda.is_available() and not use_bf16)

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        overwrite_output_dir=True,
        do_train=True,
        per_device_train_batch_size=cfg.train_batch_size,
        gradient_accumulation_steps=1,
        num_train_epochs=cfg.train_epochs,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        save_strategy="no",
        eval_strategy="no",
        logging_steps=10,
        report_to=[],
        remove_unused_columns=False,
        bf16=use_bf16,
        fp16=use_fp16,
    )

    previous_use_cache = getattr(model.config, "use_cache", None)
    if previous_use_cache is not None:
        model.config.use_cache = False

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
    )
    trainer.train()

    if previous_use_cache is not None:
        model.config.use_cache = previous_use_cache


def run_teacher_star(
    model,
    tokenizer,
    raw_dataset: Dataset,
    dataset_name: str,
    output_dir: str | None,
    cfg: TeacherStarConfig,
):
    summary: dict[str, Any] = {
        "enabled": cfg.enabled,
        "dataset_name": dataset_name,
        "config": asdict(cfg),
        "iterations": [],
    }

    if not cfg.enabled:
        return model, summary

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = _prepare_examples(raw_dataset, dataset_name, cfg.max_examples, cfg.seed)
    if not examples:
        summary["message"] = "No examples available for teacher STaR."
        return model, summary

    if output_dir:
        base_dir = Path(output_dir) / "teacher_star"
    else:
        base_dir = Path("teacher_star")
    base_dir.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    model.train()

    for star_iter in range(1, cfg.num_iterations + 1):
        prompts = [example["prompt_messages"] for example in examples]
        completions = _generate_completions(model, tokenizer, prompts, cfg, device)

        accepted: list[dict[str, Any]] = []
        failed_examples: list[dict[str, Any]] = []

        for example, completion in zip(examples, completions):
            if _verify_response(example, completion, dataset_name):
                accepted.append(
                    {
                        "prompt_messages": example["prompt_messages"],
                        "accepted_response": completion,
                        "accepted_via": "direct",
                    }
                )
            else:
                failed_examples.append(example)

        retried = 0
        recovered = 0
        if cfg.rationalize_failures and failed_examples:
            retry_prompts = [_build_rationalization_prompt(example, dataset_name) for example in failed_examples]
            retry_completions = _generate_completions(model, tokenizer, retry_prompts, cfg, device)
            retried = len(failed_examples)
            for example, completion in zip(failed_examples, retry_completions):
                if _verify_response(example, completion, dataset_name):
                    accepted.append(
                        {
                            "prompt_messages": example["prompt_messages"],
                            "accepted_response": completion,
                            "accepted_via": "rationalize",
                        }
                    )
                    recovered += 1

        trained_on = 0
        if accepted:
            train_texts = _build_training_texts(tokenizer, accepted)
            trained_on = len(train_texts)
            iter_dir = base_dir / f"iter_{star_iter}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            _finetune_teacher(model, tokenizer, train_texts, cfg, iter_dir)

        iter_summary = {
            "iteration": star_iter,
            "num_examples": len(examples),
            "direct_accept": len(accepted) - recovered,
            "retried": retried,
            "recovered": recovered,
            "total_accepted": len(accepted),
            "accept_rate": float(len(accepted)) / float(len(examples)),
            "trained_on_examples": trained_on,
        }
        summary["iterations"].append(iter_summary)

        with (base_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return model, summary
