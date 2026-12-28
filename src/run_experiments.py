"""Assignment 2 deneylerini sırayla çalıştırır.

    python -m src.run_experiments            # bütün deneyler
    python -m src.run_experiments --only byt5_small_clean

Biten deneyler (run_config.json yazılmış olanlar) atlanır; yarıda kalırsa aynı komut kaldığı
deneyden devam eder. Model seçimi dev kümesinde yapılır, test skoru yalnızca raporlanır.
"""
import argparse
import gc
import json
import os
import subprocess
import sys

import pandas as pd
import torch

from .align import build_nmt_datasets
from .nmt import load_byt5, train_byt5, translate
from .utils import compute_metrics

OUT_DIR = "outputs"

# Small deneyleri yalnızca eğitim verisini değiştirir; base deneyleri aynı veriyle büyük modeli dener.
# Base, AdamW ile 12 GB'lık GPU'ya sığmıyor; bu yüzden Adafactor ve checkpointing kullanılır.
BASE = {"model_name": "google/byt5-base", "lr": 1e-3, "optimizer_name": "adafactor",
        "grad_checkpointing": True}
EXPERIMENTS = {
    "byt5_small_clean": {"data": "clean", "epochs": 30, "eval_every": 3},
    "byt5_small_aligned": {"data": "aligned", "epochs": 15},
    "byt5_small_full": {"data": "full", "epochs": 10},
    "byt5_base_aligned": {"data": "aligned", "epochs": 15, **BASE},
    "byt5_base_full": {"data": "full", "epochs": 10, **BASE},
}


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_experiment(name, sets):
    """Modeli eğitir (gerekiyorsa), sonra dev ve test tahminlerini kaydeder."""
    config = dict(EXPERIMENTS[name])
    data = config.pop("data")
    out_dir = os.path.join(OUT_DIR, name)
    if not os.path.exists(os.path.join(out_dir, "run_config.json")):
        train_byt5(sets[data], sets["dev"], out_dir, **config)
        free_memory()

    scores_path = os.path.join(out_dir, "scores.json")
    if os.path.exists(scores_path):
        return
    model, tokenizer = load_byt5(out_dir)
    scores = {"data": data}
    for split in ("dev", "test"):
        df = sets[split].copy()
        df["tahmin"] = translate(model, tokenizer, df["kaynak"], num_beams=4)
        df.to_csv(os.path.join(out_dir, f"{split}_predictions.csv"), index=False, encoding="utf-8")
        scores[split] = compute_metrics(df["tahmin"], df["hedef"])
    with open(scores_path, "w", encoding="utf-8") as handle:
        json.dump(scores, handle, ensure_ascii=False, indent=2)


def results_table():
    """Biten deneylerin dev ve test skorlarını dev Score'a göre sıralı tablo olarak döndürür."""
    rows = []
    for name in EXPERIMENTS:
        path = os.path.join(OUT_DIR, name, "scores.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                scores = json.load(handle)
            rows.append({"Model": name, "Eğitim verisi": scores["data"],
                         **{f"{split} {metric}": round(value, 2)
                            for split in ("dev", "test") for metric, value in scores[split].items()}})
    table = pd.DataFrame(rows)
    return table.sort_values("dev Score", ascending=False, ignore_index=True) if rows else table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--run", choices=list(EXPERIMENTS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run:
        run_experiment(args.run, build_nmt_datasets())
        return

    # Her deney ayrı süreçte çalışır: biri çökerse diğerleri etkilenmez, çöken bir kez daha denenir.
    for name in args.only:
        scores_path = os.path.join(OUT_DIR, name, "scores.json")
        for attempt in (1, 2):
            if os.path.exists(scores_path):
                break
            print(f"\n=== {name} (deneme {attempt}) ===", flush=True)
            subprocess.run([sys.executable, "-m", "src.run_experiments", "--run", name])
        print(f"{name}: {'tamam' if os.path.exists(scores_path) else 'BAŞARISIZ'}", flush=True)

    table = results_table()
    print(table.to_string())
    if len(table):
        table.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
