"""Longformer document classification (Python 3.13, transformers 5, Lightning 2).

Data files are JSON lines (optionally .gz), one {"text": ..., "label": ...} per line.
"""
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import argparse
import gzip
import json
import logging
from functools import partial
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_scheduler
from transformers.optimization import Adafactor

from heat_kernel import add_heat_kernel

logger = logging.getLogger(__name__)

TEXT_FIELD = "text"
LABEL_FIELD = "label"

# Only needed for models pretrained with S2 data
ADDITIONAL_TOKENS = [
    "<|sec|>", "</|sec|>", "<|sec-title|>", "</|sec-title|>",
    "<|abs|>", "</|abs|>", "<|title|>", "</|title|>",
    "<|sent|>", "<|par|>",
]

SCHEDULERS = ["linear", "cosine", "cosine_with_restarts", "polynomial"]


def read_jsonl(path: str, limit: int | None = None) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    data = []
    with opener(path, "rt", encoding="utf-8") as fin:
        for line in fin:
            if limit and len(data) >= limit:
                break
            if line.strip():
                data.append(json.loads(line))
    return data


class ClassificationDataset(Dataset):
    def __init__(self, path, tokenizer, max_length, label_to_idx, num_samples=None):
        self.data = read_jsonl(path, num_samples)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_to_idx = label_to_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # Adds <s> and </s>, and keeps </s> when the text is truncated
        ids = self.tokenizer(item[TEXT_FIELD], truncation=True, max_length=self.max_length)["input_ids"]
        return torch.tensor(ids), torch.tensor(self.label_to_idx[item[LABEL_FIELD]])


def collate_fn(batch, pad_token_id):
    input_ids, labels = zip(*batch)
    input_ids = nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    attention_mask = (input_ids != pad_token_id).long()
    return input_ids, attention_mask, torch.stack(labels)


class LongformerClassifier(pl.LightningModule):
    def __init__(self, **hparams):
        super().__init__()
        self.save_hyperparameters()
        hp = self.hparams

        self.tokenizer = AutoTokenizer.from_pretrained(hp.tokenizer or hp.model_name, add_prefix_space=True)
        if hp.add_tokens:
            self.tokenizer.add_tokens(ADDITIONAL_TOKENS)

        kwargs = {"add_pooling_layer": False, "dtype": torch.float32}
        if hp.attention_window and not hp.use_roberta:
            kwargs["attention_window"] = hp.attention_window
        name = "FacebookAI/roberta-large" if hp.use_roberta else hp.model_name
        self.model = AutoModel.from_pretrained(name, **kwargs)
        self.model.config.use_cache = False
        self.model.activation_checkpointing_enable()
        self.model.train()
        if len(self.tokenizer) > self.model.config.vocab_size:
            self.model.resize_token_embeddings(len(self.tokenizer))
        if hp.get("heat_kernel"):
            add_heat_kernel(self.model, hp.heat_kernel_order, hp.theta, global_heat=True)

        # RoBERTa-style models reserve 2 positions: 4098 -> 4096, 514 -> 512
        self.max_length = self.model.config.max_position_embeddings - 2
        self.classifier = nn.Linear(self.model.config.hidden_size, len(hp.labels))
        self.loss_fn = nn.CrossEntropyLoss()
        self.results_path = None
        self._outputs = []
        self._train_losses = []

    def forward(self, input_ids, attention_mask):
        kwargs = {}
        if self.model.config.model_type == "longformer":
            global_mask = torch.zeros_like(input_ids)
            global_mask[:, 0] = 1  # global attention on the first token
            kwargs["global_attention_mask"] = global_mask
            # given explicitly, so that padding past 4096 (heat_kernel_order > 1) still works
            kwargs["token_type_ids"] = torch.zeros_like(input_ids)
        # Longformer pads to a multiple of the attention window by itself
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state
        return self.classifier(hidden[:, 0])

    def on_train_epoch_start(self):
        # from_pretrained() returns eval mode, which Lightning 2 preserves
        self.model.train()
        self._train_losses = []

    def training_step(self, batch, batch_idx):
        input_ids, attention_mask, labels = batch
        loss = self.loss_fn(self(input_ids, attention_mask), labels)
        # Show the mean loss of each optimizer step, not of each micro-batch
        self._train_losses.append(loss.detach())
        if (batch_idx + 1) % self.trainer.accumulate_grad_batches == 0 or self.trainer.is_last_batch:
            self.log("loss", torch.stack(self._train_losses).mean(), prog_bar=True, batch_size=len(labels))
            self._train_losses = []
        return loss

    def _eval_step(self, batch):
        input_ids, attention_mask, labels = batch
        logits = self(input_ids, attention_mask)
        loss = self.loss_fn(logits, labels)
        self._outputs.append((loss.item(), logits.argmax(-1).tolist(), labels.tolist()))

    def validation_step(self, batch, batch_idx):
        self._eval_step(batch)

    def test_step(self, batch, batch_idx):
        self._eval_step(batch)

    def _eval_end(self):
        outputs = self._outputs
        if self.trainer.world_size > 1:
            gathered = [None] * self.trainer.world_size
            torch.distributed.all_gather_object(gathered, outputs)
            outputs = [o for rank in gathered for o in rank]
        preds = [p for _, batch, _ in outputs for p in batch]
        labels = [y for _, _, batch in outputs for y in batch]
        results = {
            "val_loss": sum(o[0] for o in outputs) / len(outputs),
            "f1_macro": float(f1_score(labels, preds, average="macro")),
            "f1_micro": float(f1_score(labels, preds, average="micro")),
            "acc": sum(p == y for p, y in zip(preds, labels)) / len(labels),
        }
        self._outputs = []
        return results

    def on_validation_epoch_end(self):
        self.log_dict(self._eval_end(), prog_bar=True)

    def on_test_epoch_end(self):
        results = self._eval_end()
        results["test_loss"] = results.pop("val_loss")
        self.log_dict(results)
        if self.results_path and self.trainer.is_global_zero:
            Path(self.results_path).write_text(json.dumps(results, indent=2))
            logger.info("results saved in %s", self.results_path)

    def loader(self, path, train=False):
        hp = self.hparams
        dataset = ClassificationDataset(
            path, self.tokenizer, self.max_length,
            {label: i for i, label in enumerate(hp.labels)}, hp.num_samples,
        )
        return DataLoader(
            dataset, batch_size=hp.batch_size, shuffle=train, num_workers=hp.num_workers,
            collate_fn=partial(collate_fn, pad_token_id=self.tokenizer.pad_token_id),
        )

    def configure_optimizers(self):
        hp = self.hparams
        no_decay = ("bias", "LayerNorm.weight", "theta")
        params = list(self.named_parameters())  # includes the classifier head
        groups = [
            {"params": [p for n, p in params if not any(k in n for k in no_decay)],
             "weight_decay": hp.weight_decay},
            {"params": [p for n, p in params if any(k in n for k in no_decay)],
             "weight_decay": 0.0},
        ]
        if hp.adafactor:
            optimizer = Adafactor(groups, lr=hp.lr, scale_parameter=False, relative_step=False)
        else:
            optimizer = torch.optim.AdamW(groups, lr=hp.lr, eps=hp.adam_epsilon)

        total_steps = int(self.trainer.estimated_stepping_batches)
        scheduler = get_scheduler(
            hp.lr_scheduler, optimizer,
            num_warmup_steps=int(hp.warmup_steps * total_steps),
            num_training_steps=total_steps,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", "--model_dir", default="allenai/longformer-base-4096",
                   help="Hugging Face model name or local directory")
    p.add_argument("--tokenizer", default='roberta-base')
    p.add_argument("--train_file")
    p.add_argument("--dev_file")
    p.add_argument("--test_file")
    p.add_argument("--input_dir", help="directory to auto-detect train/dev/test files in")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--gpus", default="1", help="a count ('1', '0' for CPU) or ids ('0,1')")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--test_only", action="store_true")
    p.add_argument("--test_checkpoint")
    p.add_argument("--do_predict", action="store_true")
    p.add_argument("--num_epochs", type=int, default=15)
    p.add_argument("--train_percent_check", type=float, default=1.0)
    p.add_argument("--val_percent_check", type=float, default=1.0)
    p.add_argument("--test_percent_check", type=float, default=1.0)
    p.add_argument("--val_check_interval", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--adam_epsilon", type=float, default=1e-8)
    p.add_argument("--warmup_steps", type=float, default=0.1, help="fraction of total steps")
    p.add_argument("--lr_scheduler", choices=SCHEDULERS, default="linear")
    p.add_argument("--adafactor", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--num_samples", type=int)
    p.add_argument("--attention_window", type=int, default=256)
    p.add_argument("--add_tokens", action="store_true")
    p.add_argument("--use_roberta", action="store_true")
    p.add_argument("--remove_checkpoint", action="store_true")
    p.add_argument("--heat_kernel", type=bool, default=True)
    p.add_argument("--heat_kernel_order", type=int, default=4)
    p.add_argument("--theta", type=float, default=1/300, help="initial theta, multiplied by 300")
    args = p.parse_args()

    if args.input_dir:
        for f in sorted(Path(args.input_dir).iterdir()):
            if "train" in f.name:
                args.train_file = str(f)
            elif "dev" in f.name or "val" in f.name:
                args.dev_file = str(f)
            elif "test" in f.name:
                args.test_file = str(f)

    if not 0 <= args.warmup_steps <= 1:
        p.error("--warmup_steps must be between 0 and 1")
    if args.heat_kernel and (args.use_roberta or args.heat_kernel_order < 1):
        p.error("--heat_kernel needs Longformer and --heat_kernel_order of at least 1")
    if args.test_only:
        if not (args.test_checkpoint and args.test_file):
            p.error("--test_only needs --test_checkpoint and --test_file")
    elif not (args.train_file and args.dev_file):
        p.error("training needs --train_file and --dev_file (or --input_dir)")
    if args.do_predict and not args.test_file:
        p.error("--do_predict needs --test_file")
    return args


def hardware(gpus: str) -> dict:
    if "," in gpus:
        devices = [int(i) for i in gpus.split(",") if i]
        count = len(devices)
    else:
        devices = count = int(gpus)
    if count == 0:
        return {"accelerator": "cpu", "devices": 1}
    return {"accelerator": "gpu", "devices": devices, "strategy": "ddp" if count > 1 else "auto"}


def main():
    # Keep other libraries' INFO messages (logged on the root logger) out of the console
    logging.basicConfig(level=logging.WARNING)
    logger.setLevel(logging.INFO)
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    hw = hardware(args.gpus)
    precision = "16-mixed" if args.fp16 else "32-true"
    single = {**hw, "precision": precision, "logger": False, "limit_test_batches": args.test_percent_check}
    if hw["accelerator"] == "gpu":
        # evaluate on one device so that no sample is counted twice
        single |= {"devices": hw["devices"][:1] if isinstance(hw["devices"], list) else 1, "strategy": "auto"}

    if args.test_only:
        model = LongformerClassifier.load_from_checkpoint(args.test_checkpoint, map_location="cpu")
        model.results_path = str(Path(args.test_checkpoint).with_suffix(".results.json"))
        pl.Trainer(**single).test(model, model.loader(args.test_file))
        return

    # One label mapping shared by all splits, stored in the checkpoint
    files = [args.train_file, args.dev_file]
    labels = sorted({row[LABEL_FIELD] for f in files for row in read_jsonl(f)})
    model = LongformerClassifier(**vars(args), labels=labels)

    tb_logger = TensorBoardLogger(save_dir=args.save_dir, name="pl-logs", version=0)
    checkpoint = ModelCheckpoint(
        dirpath=Path(args.save_dir) / "version_0" / "checkpoints",
        filename="ep-{epoch}_acc-{acc:.3f}",
        auto_insert_metric_name=False,
        monitor="acc", mode="max", save_top_k=1, verbose=True,
    )
    trainer = pl.Trainer(
        **hw,
        precision=precision,
        logger=tb_logger,
        callbacks=[checkpoint],
        max_epochs=args.num_epochs,
        accumulate_grad_batches=args.grad_accum,
        limit_train_batches=args.train_percent_check,
        limit_val_batches=args.val_percent_check,
        val_check_interval=args.val_check_interval,
    )
    trainer.fit(model, model.loader(args.train_file, train=True), model.loader(args.dev_file))

    if args.do_predict and trainer.is_global_zero:
        best = Path(checkpoint.best_model_path)
        model = LongformerClassifier.load_from_checkpoint(best, map_location="cpu")
        model.results_path = str(best.parent / f"results-{best.stem}.json")
        pl.Trainer(**single).test(model, model.loader(args.test_file))
        if args.remove_checkpoint:
            best.unlink()


if __name__ == "__main__":
    main()
