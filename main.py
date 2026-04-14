from distil_trainer import DistilTrainer
from distil_config import DistilConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import Dataset, load_dataset, load_from_disk
from string import Template
import argparse
import torch.distributed as dist
import os
from teacher_star import TeacherStarConfig, run_teacher_star

def parse_args():
    parser = argparse.ArgumentParser(description="Distil Trainer")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--num_prompts_per_batch", type=int, default=32, help="Number of prompts per batch")
    parser.add_argument("--ref_model_mixup_alpha", type=float, default=0.01, help="Reference model mixup alpha")
    parser.add_argument(
        "--ema_mode",
        type=str,
        default="enable",
        choices=["enable", "disable"],
        help="EMA sync mode for teacher reference model",
    )
    parser.add_argument(
        "--ema_sync_steps",
        type=int,
        default=1,
        help="How often to sync reference model when EMA is enabled",
    )
    parser.add_argument("--output_dir", type=str, help="Output directory")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="Model name")
    parser.add_argument("--dataset_name", type=str, default="tooluse", help="Dataset name", choices=["tooluse", "science"])
    parser.add_argument(
        "--teacher_star_mode",
        type=str,
        default="disable",
        choices=["enable", "disable"],
        help="Enable teacher STaR self-improvement before distillation training",
    )
    parser.add_argument("--teacher_star_iterations", type=int, default=1, help="Number of teacher STaR iterations")
    parser.add_argument("--teacher_star_max_examples", type=int, default=2048, help="Max examples for teacher STaR")
    parser.add_argument(
        "--teacher_star_generation_batch_size",
        type=int,
        default=4,
        help="Generation batch size for teacher STaR",
    )
    parser.add_argument(
        "--teacher_star_train_batch_size",
        type=int,
        default=2,
        help="Training batch size for teacher STaR",
    )
    parser.add_argument("--teacher_star_train_epochs", type=float, default=1.0, help="Training epochs for teacher STaR")
    parser.add_argument("--teacher_star_learning_rate", type=float, default=1e-5, help="Learning rate for teacher STaR")
    parser.add_argument("--teacher_star_max_new_tokens", type=int, default=512, help="Max new tokens for teacher STaR")
    parser.add_argument("--teacher_star_temperature", type=float, default=0.0, help="Sampling temperature for teacher STaR")
    parser.add_argument(
        "--teacher_star_rationalize_failures",
        action="store_true",
        help="Use rationalization retries for failed examples during teacher STaR",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    return parser.parse_args()

def load_tooluse_dataset(seed=42) -> Dataset:
    """Load and prepare tooluse dataset with formatted prompts."""
    train_dir = 'data/tooluse_data/train_data'
    raw_dataset = load_from_disk(train_dir)
    train_dataset = raw_dataset

    def format_example(example):

        teacher_prompt = Template("""
$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
""")

        return {
            "prompt": [{"role": "user", "content": example['prompt']}],
            "teacher_prompt": [{"role": "user", "content": teacher_prompt.substitute(orig_content=example['prompt'], output_text='\n'.join(example['golden_response']))}],
        }
    
    train_dataset = train_dataset.map(format_example, remove_columns=train_dataset.column_names)
    train_dataset = train_dataset.shuffle(seed=seed)
    raw_dataset = raw_dataset.shuffle(seed=seed)
    return train_dataset, raw_dataset


def load_science_dataset(seed=42) -> Dataset:
    """Load and prepare science dataset with formatted prompts."""
    path = 'data/science_data/train_data'
    print(f"Loading science dataset from {path}")
    raw_dataset = load_from_disk(path)
    dataset = raw_dataset

    def format_example(example):
        teacher_prompt = Template("""
$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
""")

        return {
            "prompt": example["messages"],
            "teacher_prompt": [
                example["messages"][0],
                {'role': 'user', 'content': teacher_prompt.substitute(
                    orig_content=example['messages'][1]['content'],
                    output_text=example['output_text']
                )},
            ],
        }

    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
    dataset = dataset.shuffle(seed=seed)
    print(f"Loaded {len(dataset)} training examples")
    raw_dataset = raw_dataset.shuffle(seed=seed)
    return dataset, raw_dataset


if __name__ == "__main__":
    args = parse_args()
    ema_enabled = args.ema_mode == "enable"
    teacher_star_enabled = args.teacher_star_mode == "enable"
    print(
        f"EMA mode: {args.ema_mode} "
        f"(sync_ref_model={ema_enabled}, sync_steps={args.ema_sync_steps}, alpha={args.ref_model_mixup_alpha})"
    )
    print(f"Teacher STaR mode: {args.teacher_star_mode}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
    )
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.dataset_name == "tooluse":
        dataset, raw_dataset = load_tooluse_dataset(args.seed)
    elif args.dataset_name == "science":
        dataset, raw_dataset = load_science_dataset(args.seed)
    else:
        raise ValueError(f"Invalid dataset name: {args.dataset_name}")

    if teacher_star_enabled:
        star_config = TeacherStarConfig(
            enabled=True,
            num_iterations=args.teacher_star_iterations,
            max_examples=args.teacher_star_max_examples,
            generation_batch_size=args.teacher_star_generation_batch_size,
            train_batch_size=args.teacher_star_train_batch_size,
            train_epochs=args.teacher_star_train_epochs,
            learning_rate=args.teacher_star_learning_rate,
            max_new_tokens=args.teacher_star_max_new_tokens,
            temperature=args.teacher_star_temperature,
            rationalize_failures=args.teacher_star_rationalize_failures,
            seed=args.seed,
        )
        teacher_model, star_summary = run_teacher_star(
            model=teacher_model,
            tokenizer=tokenizer,
            raw_dataset=raw_dataset,
            dataset_name=args.dataset_name,
            output_dir=args.output_dir,
            cfg=star_config,
        )
        print("Teacher STaR summary:")
        print(star_summary)

    config = DistilConfig(
        seed=args.seed,
        use_vllm = True,
        vllm_mode="colocate",
        vllm_tensor_parallel_size=1, 
        vllm_gpu_memory_utilization=0.3,
        vllm_enable_sleep_mode=True, 
        learning_rate = args.learning_rate,
        warmup_ratio = 0.1,
        lr_scheduler_type = "cosine",
        logging_steps = 1,
        bf16 = True,
        fp16 = False,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = args.num_prompts_per_batch,
        max_prompt_length = 1024,
        max_completion_length = 1024,
        num_train_epochs = args.num_train_epochs,
        num_iterations = 1,
        num_generations = 1,
        save_steps = 100,
        max_grad_norm = 1,
        report_to = "wandb",
        output_dir = args.output_dir,
        log_completions = False, # True for debugging
        sync_ref_model = ema_enabled,
        ref_model_sync_steps = args.ema_sync_steps,
        ref_model_mixup_alpha = args.ref_model_mixup_alpha,
        vllm_importance_sampling_correction = True,
        num_loss_tokens_to_skip = 3,
    )
    trainer = DistilTrainer(
        model=model,
        ref_model=teacher_model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
