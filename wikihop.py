"""Wikihop with Longformer (Python 3.13, transformers 5, Lightning 2).

"Longformer: The Long-Document Transformer", Beltagy et al, 2020: https://arxiv.org/abs/2004.05150

1. Download http://qangaroo.cs.ucl.ac.uk/ and unzip qangaroo_v1.1.zip
2. Tokenize and save the data (a few minutes):
     python wikihop.py --prepare-data --data-dir /path/to/qangaroo_v1.1/wikihop
3. Train:
     python wikihop.py --save-dir out --save-prefix longformer_base_4096_wikihop \
         --data-dir /path/to/qangaroo_v1.1/wikihop --num-epochs 15

Every candidate has global attention, so with --heat-kernel only the local heat is used.
"""
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import argparse
import json
import logging
import random
import time
from itertools import chain
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from heat_kernel import add_heat_kernel

SPECIAL_TOKENS = ["[question]", "[/question]", "[ent]", "[/ent]"]
SENTENCE_DOC_TOKENS = ["<doc-s>", "</doc-s>"]


def normalize_string(s: str) -> str:
    for old, new in [(" .", "."), (" ,", ","), (" !", "!"), (" ?", "?"), ("( ", "("), (" )", ")"), (" 's", "'s")]:
        s = s.replace(old, new)
    return " ".join(s.strip().split())


def get_tokenizer(name: str = "roberta-base", sentence_tokenize: bool = False):
    # roberta-base and roberta-large tokenizers are the same
    tokenizer = AutoTokenizer.from_pretrained(name, add_prefix_space=True)
    tokenizer.add_tokens(SPECIAL_TOKENS + (SENTENCE_DOC_TOKENS if sentence_tokenize else []))
    # documents are tokenized in full and cut into chunks later, so the 512 limit of roberta does not apply
    tokenizer.model_max_length = int(1e9)
    return tokenizer


def preprocess_wikihop(infile, tokenizer_name="roberta-base", sentence_tokenize=False):
    tokenizer = get_tokenizer(tokenizer_name, sentence_tokenize)

    if sentence_tokenize:
        from nltk.tokenize import sent_tokenize  # needs the nltk "punkt_tab" data

        def tok(s):
            sentences = sent_tokenize(normalize_string(s))
            return list(chain.from_iterable(["<s>"] + tokenizer.tokenize(x) + ["</s>"] for x in sentences))

        doc_start, doc_end = "<doc-s>", "</doc-s>"
    else:
        def tok(s):
            return tokenizer.tokenize(normalize_string(s))

        doc_start = doc_end = "</s>"

    with open(infile) as fin:
        data = json.load(fin)
    print(f"Read data, {len(data)} instances")

    t1 = time.time()
    for n, instance in enumerate(data):
        if n % 100 == 0:
            print(f"Finished {n} instances of {len(data)}, total time={time.time() - t1:.0f}s")
        instance["query_tokens"] = ["[question]"] + tok(instance["query"]) + ["[/question]"]
        instance["supports_tokens"] = [[doc_start] + tok(s) + [doc_end] for s in instance["supports"]]
        instance["candidate_tokens"] = [["[ent]"] + tok(c) + ["[/ent]"] for c in instance["candidates"]]
        instance["answer_index"] = instance["candidates"].index(instance["answer"])
    print("Finished tokenizing")
    return data


def preprocess_wikihop_train_dev(rootdir, tokenizer_name="roberta-base", sentence_tokenize=False):
    suffix = ".sentence.tokenized.json" if sentence_tokenize else ".tokenized.json"
    for split in ["dev", "train"]:
        print(f"Processing {split} split")
        data = preprocess_wikihop(Path(rootdir) / f"{split}.json", tokenizer_name, sentence_tokenize)
        (Path(rootdir) / f"{split}{suffix}").write_text(json.dumps(data))


class WikihopQADataset(Dataset):
    def __init__(self, filepath, shuffle_candidates, tokenizer):
        print(f"Reading cached data from {filepath}")
        with open(filepath) as fin:
            self.instances = json.load(fin)
        self.shuffle_candidates = shuffle_candidates
        self.tokenizer = tokenizer

    @staticmethod
    def collate_single_item(x):
        # batch size is 1, gradients are accumulated instead
        assert len(x) == 1
        candidate_ids, support_ids, predicted_indices, answer = x[0]
        return candidate_ids.unsqueeze(0), support_ids.unsqueeze(0), predicted_indices, answer

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, idx):
        instance = self.instances[idx]
        candidate_tokens = instance["candidate_tokens"]
        supports_tokens = instance["supports_tokens"]
        answer_index = instance["answer_index"]

        candidate_order = list(range(len(candidate_tokens)))
        support_order = list(range(len(supports_tokens)))
        if self.shuffle_candidates:
            random.shuffle(candidate_order)
            random.shuffle(support_order)
            answer_index = candidate_order.index(answer_index)

        # <s> [question] ... [/question] [ent] candidate 1 [/ent] [ent] candidate 2 [/ent] ...
        all_candidate_tokens = ["<s>"] + instance["query_tokens"]
        all_candidate_tokens += chain.from_iterable(candidate_tokens[k] for k in candidate_order)
        all_support_tokens = list(chain.from_iterable(supports_tokens[k] for k in support_order))

        candidate_ids = self.tokenizer.convert_tokens_to_ids(all_candidate_tokens)
        support_ids = self.tokenizer.convert_tokens_to_ids(all_support_tokens)
        # positions of the [ent] tokens, where the candidate scores are read
        predicted_indices = [k for k, token in enumerate(all_candidate_tokens) if token == "[ent]"]
        return (torch.tensor(candidate_ids), torch.tensor(support_ids),
                torch.tensor(predicted_indices), torch.tensor([answer_index]))


class WikihopQAModel(pl.LightningModule):
    def __init__(self, **hparams):
        super().__init__()
        self.save_hyperparameters()
        hp = self.hparams

        self.tokenizer = get_tokenizer(hp.tokenizer_name, hp.sentence_tokenize)
        kwargs = {"attention_window": hp.attention_window} if hp.attention_window else {}
        self.longformer = AutoModel.from_pretrained(
            hp.model_name, add_pooling_layer=False, dtype=torch.float32, **kwargs)
        self.longformer.train()
        self.longformer.resize_token_embeddings(len(self.tokenizer))  # the special tokens
        if hp.heat_kernel:
            # all candidates have global attention, so only the local heat is used
            add_heat_kernel(self.longformer, hp.heat_kernel_order, hp.theta, global_heat=False)
        self.answer_score = nn.Linear(self.longformer.config.hidden_size, 1, bias=False)
        self.loss_fn = nn.CrossEntropyLoss(reduction="sum")
        self._window = []  # train metrics of the current gradient update

    def encode(self, candidate_ids, support_ids):
        """Returns a list of activations, one for each chunk of the supporting documents."""
        hp = self.hparams
        truncate = hp.truncate_seq_len or 10**9
        candidate_len, support_len = candidate_ids.size(1), support_ids.size(1)

        def run(token_ids):
            global_mask = torch.zeros_like(token_ids)
            global_mask[:, :candidate_len] = 1  # global attention to all candidates
            return self.longformer(
                token_ids, attention_mask=torch.ones_like(token_ids), global_attention_mask=global_mask,
                token_type_ids=torch.zeros_like(token_ids),
            ).last_hidden_state

        if candidate_len + support_len <= hp.max_seq_len:
            return [run(torch.cat([candidate_ids, support_ids], dim=1))]

        activations = []
        available = hp.max_seq_len - candidate_len
        for start in range(0, support_len, available):
            end = min(start + available, support_len, truncate)
            activations.append(run(torch.cat([candidate_ids, support_ids[:, start:end]], dim=1)))
            if end == truncate:
                break
        return activations

    def forward(self, candidate_ids, support_ids, prediction_indices, correct_index):
        """One instance: question, candidates, supporting documents and the correct answer.

        candidate_ids: (1, candidate_length), <s> [question] ... [/question] [ent] candidate 1 [/ent] ...
        support_ids: (1, support_length), </s> document 1 </s> </s> document 2 </s> ...
        prediction_indices: (num_candidates,), the [ent] positions in candidate_ids
        correct_index: (1,)
        """
        # every chunk contains all the candidates, so the indices are valid in each one
        scores = [self.answer_score(a.index_select(1, prediction_indices)).squeeze(-1)
                  for a in self.encode(candidate_ids, support_ids)]
        total = torch.stack(scores, dim=-1).sum(dim=-1)  # (1, num_candidates)
        return self.loss_fn(total, correct_index), total.argmax(dim=1)

    def on_train_epoch_start(self):
        # from_pretrained() returns eval mode, which Lightning 2 preserves
        self.longformer.train()
        self._window = []

    def training_step(self, batch, batch_idx):
        loss, predicted = self(*batch)
        self._window.append((loss.detach(), (predicted == batch[3]).float().mean()))
        if (batch_idx + 1) % self.trainer.accumulate_grad_batches == 0 or self.trainer.is_last_batch:
            # the mean over the gradient update, not over one instance
            losses, accuracies = zip(*self._window)
            self.log("loss", torch.stack(losses).mean(), prog_bar=True, batch_size=1)
            self.log("accuracy", torch.stack(accuracies).mean(), batch_size=1)
            self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"], batch_size=1)
            self._window = []
        return loss

    def validation_step(self, batch, batch_idx):
        loss, predicted = self(*batch)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True, batch_size=1)
        self.log("val_accuracy", (predicted == batch[3]).float().mean(), prog_bar=True,
                 sync_dist=True, batch_size=1)

    def configure_optimizers(self):
        hp = self.hparams
        params = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        groups = [
            {"params": [p for n, p in params if "theta" not in n], "weight_decay": hp.weight_decay},
            {"params": [p for n, p in params if "theta" in n], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(
            [g for g in groups if g["params"]], lr=hp.lr, betas=(0.9, hp.beta2))
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=hp.warmup,
            num_training_steps=int(self.trainer.estimated_stepping_batches))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def loader(self, split):
        hp = self.hparams
        suffix = ".sentence.tokenized.json" if hp.sentence_tokenize else ".tokenized.json"
        train = split == "train"
        dataset = WikihopQADataset(Path(hp.data_dir) / f"{split}{suffix}", train, self.tokenizer)
        # Lightning adds the distributed sampler by itself
        return DataLoader(dataset, batch_size=1, num_workers=hp.num_workers, shuffle=train,
                          collate_fn=WikihopQADataset.collate_single_item)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare-data", action="store_true")
    p.add_argument("--save-dir", default="results")
    p.add_argument("--save-prefix", default="wikihop")
    p.add_argument("--data-dir", required=True, help="/path/to/wikihop")
    p.add_argument("--model-name", default="allenai/longformer-base-4096")
    p.add_argument("--tokenizer-name", default="roberta-base")
    p.add_argument("--num-gpus", type=int, default=1, help="0 for CPU")
    p.add_argument("--batch-size", type=int, default=32, help="instances per gradient update, per GPU")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--num-epochs", type=int, default=15)
    p.add_argument("--val-check-interval", type=int, default=250, help="gradient updates between validations")
    p.add_argument("--warmup", type=int, default=200, help="warmup steps")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--beta2", type=float, default=0.98)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--truncate-seq-len", type=int, default=None, help="default: use all of the context")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-from-checkpoint")
    p.add_argument("--fp16", type=bool, default=False)
    p.add_argument("--sentence-tokenize", action="store_true")
    p.add_argument("--attention-window", type=int, default=128)
    p.add_argument("--heat-kernel", type=bool, default=True)
    p.add_argument("--heat-kernel-order", type=int, default=4)
    p.add_argument("--theta", type=float, default=1/300)
    args = p.parse_args()
    if not args.prepare_data and not (args.save_dir and args.save_prefix):
        p.error("training needs --save-dir and --save-prefix")
    if args.heat_kernel and args.heat_kernel_order < 1:
        p.error("--heat-kernel-order must be at least 1")
    if args.attention_window and args.attention_window % 2:
        p.error("--attention-window must be even")
    return args


def main(args):
    logging.basicConfig(level=logging.WARNING)  # keep other libraries' INFO messages out
    if args.prepare_data:
        preprocess_wikihop_train_dev(args.data_dir, args.tokenizer_name, args.sentence_tokenize)
        return

    pl.seed_everything(args.seed, workers=True)
    model = WikihopQAModel(**vars(args))

    checkpoint = ModelCheckpoint(
        dirpath=Path(args.save_dir) / args.save_prefix, filename="checkpoint",
        save_top_k=1, verbose=True, monitor="val_accuracy", mode="max",
    )
    trainer = pl.Trainer(
        accelerator="gpu" if args.num_gpus else "cpu",
        devices=max(1, args.num_gpus),
        strategy="ddp" if args.num_gpus > 1 else "auto",
        precision="16-mixed" if args.fp16 else "32-true",
        logger=TensorBoardLogger(args.save_dir, name=args.save_prefix, version=0),
        callbacks=[checkpoint],
        max_epochs=args.num_epochs,
        accumulate_grad_batches=args.batch_size,  # batches have one instance
        val_check_interval=args.val_check_interval * args.batch_size,
    )
    trainer.fit(model, model.loader("train"), model.loader("dev"), ckpt_path=args.resume_from_checkpoint)


if __name__ == "__main__":
    main(parse_args())
