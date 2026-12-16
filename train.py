import argparse
import os
import numpy as np
import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoTokenizer, Trainer, TrainingArguments

from model import NLI, NLIConfig, collate_fn, MAX_LENGTH


def load_nli_datasets(dataset_names):
    train_splits = []

    if "mnli" in dataset_names:
        mnli = load_dataset("nyu-mll/multi_nli")
        train_mnli = mnli["train"].select_columns(["premise", "hypothesis", "label"])
        train_mnli = train_mnli.filter(
            lambda x: x["premise"] is not None
            and x["hypothesis"] is not None
            and x["label"] in (0, 1, 2)
        )
        train_splits.append(train_mnli)
    else:
        mnli = load_dataset("nyu-mll/multi_nli")

    if "snli" in dataset_names:
        snli = load_dataset("stanfordnlp/snli")
        train_snli = snli["train"].select_columns(["premise", "hypothesis", "label"])
        train_snli = train_snli.filter(
            lambda x: x["premise"] is not None
            and x["hypothesis"] is not None
            and x["label"] in (0, 1, 2)
        )
        train_splits.append(train_snli)

    if "anli" in dataset_names:
        anli = load_dataset("facebook/anli")
        for split in ("train_r1", "train_r2", "train_r3"):
            ds = anli[split].select_columns(["premise", "hypothesis", "label"])
            ds = ds.filter(
                lambda x: x["premise"] is not None
                and x["hypothesis"] is not None
                and x["label"] in (0, 1, 2)
            )
            train_splits.append(ds)

    train_ds = (
        concatenate_datasets(train_splits)
        if len(train_splits) > 1
        else train_splits[0]
    )
    train_ds = train_ds.shuffle(seed=42)

    val_ds = mnli["validation_matched"].select_columns(
        ["premise", "hypothesis", "label"]
    )
    val_ds = val_ds.filter(
        lambda x: x["premise"] is not None
        and x["hypothesis"] is not None
        and x["label"] in (0, 1, 2)
    )
    return train_ds, val_ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }


def main():
    parser = argparse.ArgumentParser(description="Train pretrained NLI model (<40M params)")
    parser.add_argument(
        "--backbone",
        type=str,
        default="microsoft/MiniLM-L12-H384-uncased",
        help="Pretrained BERT-architecture backbone (<40M params)",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="mnli,snli",
        help="Comma-separated datasets: mnli, snli, anli",
    )
    parser.add_argument("--output_dir", type=str, default="./MODEL")
    parser.add_argument("--checkpoint_dir", type=str, default="./NLIMODEL")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--num_proc", type=int, default=1)
    parser.add_argument("--allow_cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        if not args.allow_cpu:
            raise RuntimeError(
                "Khong tim thay GPU (CUDA)! Tren Colab hay vao menu: "
                "Runtime -> Change runtime type -> Hardware accelerator -> chon GPU (T4/L4/A100), "
                "sau do chay lai tu Cell 1."
            )
        print("WARNING: Dang chay tren CPU (rat cham)!")
    else:
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")

    dataset_names = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    print(f"Backbone: {args.backbone} | Datasets: {dataset_names}")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer.save_pretrained(args.output_dir)

    train_raw, val_raw = load_nli_datasets(dataset_names)
    if args.max_train_samples > 0:
        train_raw = train_raw.select(range(min(args.max_train_samples, len(train_raw))))

    print(f"Train samples: {len(train_raw):,} | Val samples: {len(val_raw):,}")

    def preprocess(batch):
        enc = tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        return {
            "input_ids": enc["input_ids"],
            "labels": batch["label"],
        }

    map_num_proc = args.num_proc if args.num_proc > 1 else None
    train_set = train_raw.map(
        preprocess,
        batched=True,
        batch_size=4096,
        num_proc=map_num_proc,
        remove_columns=train_raw.column_names,
        desc="Tokenizing train",
    )
    val_set = val_raw.map(
        preprocess,
        batched=True,
        batch_size=4096,
        num_proc=map_num_proc,
        remove_columns=val_raw.column_names,
        desc="Tokenizing val",
    )

    config = NLIConfig.from_backbone(
        args.backbone,
        nclass=3,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        sep_token_id=tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102,
    )
    model = NLI(config)
    model.load_backbone_weights(args.backbone)

    all_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"All Params: {all_params:,} | Trainable Params: {train_params:,}")
    assert all_params <= 40_000_000, f"Exceeded 40M param limit: {all_params:,}"

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    print(f"Precision: bf16={use_bf16}, fp16={use_fp16}")

    training_args = TrainingArguments(
        output_dir=args.checkpoint_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        logging_steps=200,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("Best validation metrics:", metrics)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved best model & tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
