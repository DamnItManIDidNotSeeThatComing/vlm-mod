#!/usr/bin/env python3
"""
Hybrid Pix2Struct training with 4-bit quantization (bitsandbytes)
and mixed precision (torch.compile + autocast + GradScaler).

Fixes dtype mismatch: forces all computations to float16 (no bfloat16).
"""

import os
import json
import re
from pathlib import Path
from typing import List
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.amp import GradScaler, autocast

from transformers import (
    Pix2StructForConditionalGeneration,
    Pix2StructProcessor,
    BitsAndBytesConfig
)

from tqdm import tqdm

# ----------------------------
# Config
# ----------------------------
MODEL_NAME = "google/pix2struct-base"
DATA_DIRS = [
    Path("huggingface_diagrams"),
    Path("synthetic_diagrams_large")
]

EPOCHS = 3
BATCH_SIZE = 8
LR = 2e-5
MAX_LENGTH = 128
USE_COMPILE = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch_dtype = torch.float16  # Force consistent dtype


# ----------------------------
# 1. Load 4-bit quantized model
# ----------------------------
def load_model_4bit(model_name: str):
    print("Loading 4-bit quantized model...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16  # ⚠️ strictly float16
    )

    model = Pix2StructForConditionalGeneration.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.float16
    )

    # Ensure all float tensors use float16
    for name, param in model.named_parameters():
        if param.dtype == torch.float32:
            param.data = param.data.half()

    print("Model loaded in 4-bit quantized float16 mode.")
    return model


# ----------------------------
# 2. Hybrid Wrapper
# ----------------------------
class HybridPix2Struct(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model
        embed_dim = self.model.config.vision_config.hidden_size

        self.regression_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2, dtype=torch.float16),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1, dtype=torch.float16)
        )
        self.gating_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2, dtype=torch.float16),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 2, dtype=torch.float16)
        )

        print("HybridPix2Struct initialized with float16 heads.")

    def _get_pooled_embedding(self, flattened_patches, attention_mask):
        encoder_outputs = self.model.encoder(
            flattened_patches=flattened_patches,
            attention_mask=attention_mask,
            return_dict=True
        )
        pooled = encoder_outputs.last_hidden_state.mean(dim=1)
        return pooled, encoder_outputs

    def forward(self, flattened_patches, attention_mask, decoder_input_ids, decoder_attention_mask, labels=None):
        pooled, encoder_outputs = self._get_pooled_embedding(flattened_patches, attention_mask)

        numeric_pred = self.regression_head(pooled).squeeze(-1)
        gate_logits = self.gating_head(pooled)

        lm_out = self.model(
            encoder_outputs=encoder_outputs,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            labels=labels,
            return_dict=True
        )

        return {
            "lm_loss": lm_out.loss,
            "numeric_pred": numeric_pred,
            "gate_logits": gate_logits
        }


# ----------------------------
# 3. Dataset
# ----------------------------
class ChartQADataset(Dataset):
    def __init__(self, data_dirs: List[Path], processor, max_length=128):
        self.processor = processor
        self.max_length = max_length
        self.data = []

        for data_dir in data_dirs:
            jsonl = data_dir / "dataset.jsonl"
            if not jsonl.exists():
                continue
            with open(jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        recipe = rec.get("source_recipe", {})
                        for qa in recipe.get("qa_pairs", []):
                            self.data.append({
                                "image": data_dir / rec["image_path"],
                                "question": qa["question"],
                                "answer": qa["answer"]
                            })
                    except json.JSONDecodeError:
                        pass

        print(f"Loaded {len(self.data)} QA pairs.")

    def _parse_answer(self, text):
        try:
            return True, float(text)
        except:
            nums = re.findall(r'[-+]?\d*\.\d+|\d+', str(text))
            return (True, float(nums[0])) if nums else (False, 0.0)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = Image.open(item["image"]).convert("RGB")

        q, a = item["question"], item["answer"]
        is_num, val = self._parse_answer(a)

        gate_label = torch.tensor(1 if is_num else 0)
        numeric_label = torch.tensor(val, dtype=torch.float16)

        img_enc = self.processor.image_processor(images=image, return_tensors="pt")
        txt_enc = self.processor.tokenizer(q, return_tensors="pt", max_length=self.max_length, padding="max_length", truncation=True)
        lbl_enc = self.processor.tokenizer(a, return_tensors="pt", max_length=self.max_length, padding="max_length", truncation=True)

        return {
            "flattened_patches": img_enc.flattened_patches.squeeze(0).to(torch.float16),
            "attention_mask": img_enc.attention_mask.squeeze(0),
            "decoder_input_ids": txt_enc.input_ids.squeeze(0),
            "decoder_attention_mask": txt_enc.attention_mask.squeeze(0),
            "labels": lbl_enc.input_ids.squeeze(0),
            "gate_label": gate_label,
            "numeric_label": numeric_label
        }

    def __len__(self):
        return len(self.data)


# ----------------------------
# 4. Training
# ----------------------------
def main():
    processor = Pix2StructProcessor.from_pretrained(MODEL_NAME)
    base_model = load_model_4bit(MODEL_NAME)
    hybrid = HybridPix2Struct(base_model).to(device)

    if USE_COMPILE:
        try:
            hybrid = torch.compile(hybrid, mode="reduce-overhead", fullgraph=False)
            print("Compiled model successfully.")
        except Exception as e:
            print(f"⚠️ torch.compile skipped due to: {e}")

    dataset = ChartQADataset(DATA_DIRS, processor, max_length=MAX_LENGTH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    optimizer = AdamW(hybrid.parameters(), lr=LR)
    scaler = GradScaler()
    mse_loss = nn.MSELoss()
    ce_loss = nn.CrossEntropyLoss()

    print("\n--- Training Start ---")
    hybrid.train()

    for epoch in range(EPOCHS):
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in pbar:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", dtype=torch.float16):
                out = hybrid(**{k: batch[k] for k in [
                    "flattened_patches", "attention_mask", "decoder_input_ids", "decoder_attention_mask", "labels"
                ]})
                lm_loss = out["lm_loss"] or torch.tensor(0.0, device=device)
                reg_loss = mse_loss(out["numeric_pred"], batch["numeric_label"])
                gate_loss = ce_loss(out["gate_logits"], batch["gate_label"])
                loss = lm_loss + reg_loss + gate_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

    print("\n--- Training Complete ---")
    torch.save(hybrid.state_dict(), "hybrid_pix2struct_4bit_fixed.pth")
    print("✅ Model saved: hybrid_pix2struct_4bit_fixed.pth")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float16)  # 🔒 prevent float32 fallback
    main()
