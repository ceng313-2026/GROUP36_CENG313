"""Assignment 2: ByT5 ile Akadca -> İngilizce çeviri (ince ayar ve tahmin).

Notebook bu modülü şöyle kullanır:

    from src.nmt import train_byt5, load_byt5, translate
"""
import json
import math
import os
import random
import time

# Ağırlıkların iş parçacıklarıyla yüklenmesi Windows + Python 3.15'te çöküyor; sırayla yüklenir.
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
# Hub'dan hazır GPU çekirdeği indirilmesin; standart PyTorch işlemleri yeterli.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, ByT5Tokenizer

from .data import clean_akkadian_text
from .utils import compute_metrics

PREFIX = "translate Akkadian to English: "
MAX_LEN = 512  # bayt; hizalanmış cümlelerin %99'undan fazlası bu sınırın altında


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _autocast(device):
    # ByT5 fp16'da NaN üretebiliyor; bu yüzden yalnızca bf16 kullanılır.
    enabled = device == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=enabled)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_batches(lengths, batch_size, rng):
    """Benzer uzunluktaki örnekleri aynı batch'e koyar (daha az dolgu), batch sırasını karıştırır."""
    noisy = np.asarray(lengths) * rng.uniform(0.9, 1.1, len(lengths))
    order = np.argsort(noisy)
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def encode_batch(tokenizer, sources, targets, device):
    """Kaynak ve hedefi tokenlaştırır; hedefteki dolgu -100 yapılır (kayba girmez)."""
    enc = tokenizer([PREFIX + s for s in sources], max_length=MAX_LEN, truncation=True,
                    padding=True, return_tensors="pt")
    labels = tokenizer(list(targets), max_length=MAX_LEN, truncation=True,
                       padding=True, return_tensors="pt").input_ids
    enc["labels"] = labels.masked_fill(labels == tokenizer.pad_token_id, -100)
    return enc.to(device)


@torch.inference_mode()
def translate(model, tokenizer, texts, num_beams=4, batch_size=16, length_penalty=1.0, clean=True):
    """Transliterasyon listesini çevirir; çıktı sırası girdi sırasıyla aynıdır."""
    device = model.device.type
    texts = [clean_akkadian_text(t) if clean else str(t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outputs = [""] * len(texts)
    model.eval()
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([PREFIX + texts[i] for i in idx], max_length=MAX_LEN, truncation=True,
                        padding=True, return_tensors="pt").to(device)
        with _autocast(device):
            ids = model.generate(**enc, max_new_tokens=MAX_LEN, num_beams=num_beams,
                                 length_penalty=length_penalty)
        for i, text in zip(idx, tokenizer.batch_decode(ids, skip_special_tokens=True)):
            outputs[i] = text.strip()
    return outputs


def load_byt5(path):
    """Kaydedilmiş modeli ve tokenizer'ı yükler."""
    model = AutoModelForSeq2SeqLM.from_pretrained(path).to(get_device())
    # ByT5'in sözlüğü sabittir (baytlar); dosyadan okumamak transformers sürüm farkından etkilenmez.
    return model, ByT5Tokenizer()


def train_byt5(train_df, dev_df, out_dir, model_name="google/byt5-small", epochs=10, lr=3e-4,
               batch_size=8, grad_accum=2, warmup=0.05, label_smoothing=0.0, seed=42,
               grad_checkpointing=False, optimizer_name="adamw", eval_every=1, max_steps=None):
    """ByT5'i ince ayarlar; eval_every epoch'ta bir dev Score'u ölçer, en iyi modeli
    out_dir'e kaydeder.

    Dönen tablo ölçülen her epoch için eğitim kaybını ve dev metriklerini içerir.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float32).to(device)
    if grad_checkpointing:
        model.gradient_checkpointing_enable()

    sources, targets = train_df["kaynak"].tolist(), train_df["hedef"].tolist()
    lengths = [len(s.encode()) + len(t.encode()) for s, t in zip(sources, targets)]
    steps_per_epoch = math.ceil(math.ceil(len(sources) / batch_size) / grad_accum)
    total = max_steps or steps_per_epoch * epochs
    warm = max(1, int(total * warmup))

    if optimizer_name == "adafactor":  # AdamW'nin parametre başına iki ek kopyasını tutmaz; base için gerekli
        optimizer = torch.optim.Adafactor(model.parameters(), lr=lr, foreach=False)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # Önce doğrusal ısınma, sonra doğrusal azalma.
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warm, max(0.0, (total - step) / max(1, total - warm)))
    )

    os.makedirs(out_dir, exist_ok=True)
    history, best, step = [], -1.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        started, losses = time.time(), []
        batches = make_batches(lengths, batch_size, rng)
        for number, idx in enumerate(batches, start=1):
            batch = encode_batch(tokenizer, [sources[i] for i in idx], [targets[i] for i in idx], device)
            with _autocast(device):
                logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), batch["labels"].flatten(),
                ignore_index=-100, label_smoothing=label_smoothing,
            )
            (loss / grad_accum).backward()
            losses.append(loss.item())
            if number % grad_accum == 0 or number == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step >= total:
                    break
        train_seconds = time.time() - started
        if epoch % eval_every and epoch != epochs and step < total:
            continue

        predictions = translate(model, tokenizer, dev_df["kaynak"], num_beams=1, batch_size=32)
        scores = compute_metrics(predictions, dev_df["hedef"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        **{f"dev_{k}": v for k, v in scores.items()}, "saniye": round(train_seconds)})
        print({k: round(v, 3) for k, v in history[-1].items()}, flush=True)
        if scores["Score"] > best:
            best = scores["Score"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
        if step >= total:
            break

    config = {"model_name": model_name, "epochs": epochs, "lr": lr, "batch_size": batch_size,
              "grad_accum": grad_accum, "optimizer": optimizer_name, "label_smoothing": label_smoothing, "seed": seed,
              "train_cumle": len(train_df), "en_iyi_dev_score": best}
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
    return pd.DataFrame(history)
