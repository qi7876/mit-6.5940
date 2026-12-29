import copy
import math
import os
import random
import time
import warnings
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchprofile import profile_macs
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

warnings.filterwarnings("ignore")

_device = "cuda:0"
_train_encodings = None
_test_encodings = None


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class LMDataset(Dataset):
    def __init__(self, encodings, seq_len=512):
        self.inputs = encodings.input_ids
        self.seq_len = seq_len
        self.total_tokens = self.inputs.size(1)

    def __len__(self):
        return (self.total_tokens - 1) // self.seq_len

    def __getitem__(self, index):
        begin = index * self.seq_len
        end = begin + self.seq_len
        input_ids = self.inputs[:, begin:end].squeeze(0)
        target_ids = input_ids.clone()
        return input_ids, target_ids

def get_wikitext_data(tokenizer,split="test"):
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(dataset["text"])
    return tokenizer(text, return_tensors="pt")


def load_model_tokenizer(model_id, hf_token, device=None):
    target_device = device or _device
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        token=hf_token,
    ).to(target_device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)
    return model, tokenizer


def load_gemma_and_data(model_id="google/gemma-3-270m-it", hf_token=None, device="cuda:0"):
    global _device, _train_encodings, _test_encodings
    _device = device
    model, tokenizer = load_model_tokenizer(model_id, hf_token, device=device)
    baseline_model = copy.deepcopy(model)
    recover_model = lambda: model.load_state_dict(baseline_model.state_dict())
    _train_encodings = get_wikitext_data(tokenizer, "train")
    _test_encodings = get_wikitext_data(tokenizer, "test")
    return model, tokenizer, baseline_model, recover_model, _train_encodings, _test_encodings


def train(model: nn.Module, tokenizer, pruner=None, num_steps=100, lr=1e-4, train_encodings=None, device=None):
    encodings = train_encodings if train_encodings is not None else _train_encodings
    target_device = device or _device
    print(f"\nTraining for {num_steps} steps to recover performance...")
    model.train()
    train_dataset = LMDataset(encodings, seq_len=512)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=10, num_training_steps=num_steps)
    progress_bar = tqdm(range(num_steps), desc="Training")
    step = 0
    for batch_inputs, batch_labels in train_loader:
        if step >= num_steps:
            break
        batch_inputs = batch_inputs.to(target_device)
        batch_labels = batch_labels.to(target_device)
        optimizer.zero_grad()
        outputs = model(batch_inputs, labels=batch_labels)
        loss = outputs.loss
        loss.backward()
        if pruner is not None:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in pruner.masks:
                        param.grad.mul_(pruner.masks[name])
        optimizer.step()
        scheduler.step()
        progress_bar.set_postfix({"loss": loss.item()})
        progress_bar.update(1)
        step += 1
    return model


@torch.inference_mode()
def generate_sample_text(model, tokenizer, prompt="The quick brown fox", max_length=100):
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)
    output_ids = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        pad_token_id=tokenizer.pad_token_id,
        max_length=max_length,
        do_sample=False,
    )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


@torch.inference_mode()
def evaluate(model, test_encodings=None):
    encodings = test_encodings if test_encodings is not None else _test_encodings
    model.eval()
    nlls = []
    max_length = 1024
    seq_len = encodings.input_ids.size(1)
    subset_len = min(seq_len, 4000)
    model_device = model.device
    for i in tqdm(range(0, subset_len, 512), desc="Evaluating PPL", leave=False):
        begin_loc = max(i + 512 - max_length, 0)
        end_loc = min(i + 512, seq_len)
        trg_len = end_loc - i
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(model_device)
        attention_mask = torch.ones_like(input_ids).to(model_device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        outputs = model(input_ids, attention_mask=attention_mask, labels=target_ids)
        neg_log_likelihood = outputs.loss * trg_len
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / subset_len)
    return ppl.item()


def get_model_macs(model, inputs) -> int:
    return profile_macs(model, inputs)


def get_sparsity(tensor: torch.Tensor) -> float:
    return 1 - float(tensor.count_nonzero()) / tensor.numel()


def get_model_sparsity(model: nn.Module) -> float:
    num_nonzeros, num_elements = 0, 0
    for param in model.parameters():
        num_nonzeros += param.count_nonzero()
        num_elements += param.numel()
    return 1 - float(num_nonzeros) / num_elements

def get_num_parameters(model: nn.Module, count_nonzero_only=False) -> int:
    num_counted_elements = 0
    for param in model.parameters():
        if count_nonzero_only:
            num_counted_elements += param.count_nonzero()
        else:
            num_counted_elements += param.numel()
    return num_counted_elements


def get_model_size(model: nn.Module, data_width=32, count_nonzero_only=False) -> int:
    return get_num_parameters(model, count_nonzero_only) * data_width

Byte = 8
KiB = 1024 * Byte
MiB = 1024 * KiB
GiB = 1024 * MiB


def plot_ffn_weight_distribution(model, bins=256, count_nonzero_only=False, layers_to_plot=[0, 8, 17]):
    ffn_params = []
    for name, param in model.named_parameters():
        if 'mlp' in name and param.dim() > 1:
            try:
                parts = name.split('.')
                if 'layers' in parts:
                    layer_idx = int(parts[parts.index('layers') + 1])
                    if layer_idx in layers_to_plot:
                        ffn_params.append((name, param))
            except (ValueError, IndexError):
                continue

    num_params = len(ffn_params)
    cols = 3
    rows = (num_params + cols - 1) // cols
    print(f"Plotting FFN weights for layers {layers_to_plot}...")

    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.5 * rows))
    if isinstance(axes, np.ndarray):
        axes = axes.ravel()
    else:
        axes = [axes]

    for i, (name, param) in enumerate(ffn_params):
        ax = axes[i]
        param_data = param.detach().view(-1).cpu().float().numpy()

        if count_nonzero_only:
            param_data = param_data[param_data != 0]

        ax.hist(param_data, bins=bins, density=True, color='blue', alpha=0.5)

        max_abs = np.max(np.abs(param_data))
        ax.set_xlim(-max_abs, max_abs)

        clean_name = name.replace('model.layers.', 'L').replace('.mlp.', '.')
        ax.set_title(clean_name, fontsize=10)

        if i % cols == 0:
            ax.set_ylabel('Density')

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    fig.tight_layout()
    fig.subplots_adjust(top=1.0 - (0.05 / max(1, rows/4)))
    plt.show()
