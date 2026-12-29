"""Assignment 2 sonuç analizi: baseline karşılaştırması, belirsizlik, çeviri geleneği, grafikler.

    from src.analysis import baseline_scores, bootstrap_scores, bootstrap_difference
"""
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import SRC_COL, TGT_COL
from .models import run_baselines, selected_baseline
from .utils import COLOR_NEUTRAL, COLOR_SOURCE, COLOR_TARGET, compute_metrics

# İki çeviri kaynağının aynı şeyi farklı yazdığı yerler (yorumlama için; skora karışmaz).
CONVENTIONS = {
    "son of": r"\bson of\b",
    "s. (kısaltma)": r"\bs\. ",
    "Witnessed by": r"\bWitnessed by\b",
    "Witness(es):": r"\bWitness(?:es)?:",
    "ḫ / Ḫ harfi": r"[ḫḪ]",
}


def as_baseline_frame(df):
    """kaynak/hedef sütunlarını Assignment 1 modellerinin beklediği adlara çevirir."""
    return df.rename(columns={"kaynak": SRC_COL, "hedef": TGT_COL})


def dataset_summary(sets):
    """Her küme için cümle, tablet sayısı ve ortanca kelime uzunlukları."""
    return pd.DataFrame([{
        "Küme": name, "Cümle": len(df), "Tablet": df["doc_id"].nunique(),
        "Ortanca kaynak kelime": int(df["kaynak"].str.split().str.len().median()),
        "Ortanca çeviri kelime": int(df["hedef"].str.split().str.len().median()),
    } for name, df in sets.items()]).set_index("Küme")


def leakage_report(sets, train_names=("clean", "aligned")):
    """Eğitim kümeleri ile dev/test arasındaki ortak tablet ve birebir ortak çift sayısı."""
    rows = []
    for train in train_names:
        pairs = set(zip(sets[train]["kaynak"], sets[train]["hedef"]))
        for split in ("dev", "test"):
            df = sets[split]
            rows.append({
                "Eğitim": train, "Değerlendirme": split,
                "Ortak tablet": len(set(sets[train]["doc_id"]) & set(df["doc_id"])),
                "Birebir ortak çift": sum(p in pairs for p in zip(df["kaynak"], df["hedef"])),
            })
    return pd.DataFrame(rows)


def baseline_scores(train_df, eval_df):
    """Assignment 1'deki beş baseline'ı cümle düzeyindeki kümelerde çalıştırır."""
    return run_baselines(as_baseline_frame(train_df), as_baseline_frame(eval_df))


def baseline_predictions(train_df, eval_df):
    """Assignment 1'de seçilen baseline'ın tahminleri."""
    return selected_baseline(as_baseline_frame(train_df), as_baseline_frame(eval_df))


def load_history(name, out_dir="outputs"):
    return pd.read_csv(os.path.join(out_dir, name, "history.csv"))


def load_predictions(name, split, out_dir="outputs"):
    """Kaydedilmiş tahminler (keep_default_na: "null" gibi çeviriler boş değer sayılmasın)."""
    return pd.read_csv(os.path.join(out_dir, name, f"{split}_predictions.csv"), keep_default_na=False)


# --------------------------------------------------------------------------
# Belirsizlik: tablet bazında bootstrap
# --------------------------------------------------------------------------
def bootstrap_scores(predictions, references, groups, n_boot=1000, seed=42):
    """Tabletleri yerine koyarak yeniden örnekler; {model: n_boot adet Score} döndürür.

    Aynı tabletin cümleleri birbirine bağlı olduğundan cümle değil tablet örneklenir. Bütün
    modeller aynı örneklemlerde ölçülür, böylece farkları doğrudan karşılaştırılabilir.
    """
    from sacrebleu.metrics import BLEU, CHRF

    codes = pd.factorize(pd.Series(list(groups)))[0]
    n_groups = codes.max() + 1
    draws = np.random.default_rng(seed).integers(0, n_groups, size=(n_boot, n_groups))
    refs = [[str(r) for r in references]]
    result = {}
    for name, preds in predictions.items():
        preds = [str(p) for p in preds]
        parts = []
        for metric in (BLEU(), CHRF(word_order=2)):
            # Metrikler toplanabilir sayımlardan hesaplanır; her turda yalnızca sayımlar toplanır.
            stats = np.array(metric._extract_corpus_statistics(preds, refs), dtype=float)
            per_group = np.zeros((n_groups, stats.shape[1]))
            np.add.at(per_group, codes, stats)
            parts.append([metric._compute_score_from_stats(per_group[d].sum(axis=0).astype(int).tolist()).score
                          for d in draws])
        result[name] = np.sqrt(np.array(parts[0]) * np.array(parts[1]))
    return result


def bootstrap_difference(boot, better, others):
    """better modelinin diğerlerinden Score farkı için %95 aralık ve önde olduğu tur oranı."""
    rows = []
    for other in others:
        diff = boot[better] - boot[other]
        low, high = np.percentile(diff, [2.5, 97.5])
        rows.append({"Karşılaştırma": f"{better} − {other}", "%95 alt": low, "%95 üst": high,
                     "Önde olduğu tur (%)": 100 * (diff > 0).mean()})
    return pd.DataFrame(rows).set_index("Karşılaştırma")


# --------------------------------------------------------------------------
# Çeviri geleneği ve uzunluk analizi
# --------------------------------------------------------------------------
def convention_table(named_texts):
    """Her metin kümesinde ilgili yazımı içeren çevirilerin yüzdesi."""
    return pd.DataFrame({
        name: {label: 100 * pd.Series(list(texts)).str.contains(pattern).mean()
               for label, pattern in CONVENTIONS.items()}
        for name, texts in named_texts.items()
    }).T


def unify_conventions(texts):
    """İki geleneği tek yazıma indirir. Yalnızca teşhis içindir, resmi skorda kullanılmaz."""
    texts = pd.Series([str(t) for t in texts])
    return (texts.str.replace(r"\bs\. ", "son of ", regex=True)
            .str.replace(r"\bWitness(?:es)?: ", "Witnessed by ", regex=True)
            .str.replace("ḫ", "h").str.replace("Ḫ", "H").tolist())


def scores_by_length(df, predictions, edges=(0, 6, 12, math.inf)):
    """Kaynak kelime sayısı grubuna göre her modelin Score'u."""
    lengths = df["kaynak"].str.split().str.len().to_numpy()
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        idx = np.flatnonzero((lengths > low) & (lengths <= high))
        label = f"{low + 1}+ kelime" if high == math.inf else f"{low + 1}-{high} kelime"
        rows.append({"Uzunluk": label, "Cümle": len(idx), **{
            name: compute_metrics([preds[i] for i in idx], df["hedef"].iloc[idx])["Score"]
            for name, preds in predictions.items()}})
    return pd.DataFrame(rows).set_index("Uzunluk")


# --------------------------------------------------------------------------
# Grafikler
# --------------------------------------------------------------------------
def plot_training(histories):
    """Epoch'a göre eğitim kaybı (sol) ve dev Score (sağ)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (name, history), color in zip(histories.items(), (COLOR_TARGET, COLOR_SOURCE)):
        for ax, column in zip(axes, ("train_loss", "dev_Score")):
            ax.plot(history["epoch"], history[column], marker="o", markersize=4, linewidth=2,
                    color=color, label=name)
        best = history.loc[history["dev_Score"].idxmax()]
        axes[1].annotate(f"{best['dev_Score']:.1f}", (best["epoch"], best["dev_Score"]),
                         textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    for ax, title in zip(axes, ("Eğitim kaybı", "Dev Score (greedy)")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylim(bottom=0)
    axes[1].set_ylim(0, 1.15 * max(history["dev_Score"].max() for history in histories.values()))
    axes[0].legend()
    fig.tight_layout()
    plt.show()


def plot_score_intervals(boot, point_scores):
    """Test Score'ları ve tablet bootstrap'ından %95 aralıkları."""
    names = sorted(boot, key=lambda name: point_scores[name])
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.5 * len(names)))
    for name in names:
        low, high = np.percentile(boot[name], [2.5, 97.5])
        color = COLOR_SOURCE if name == names[-1] else COLOR_NEUTRAL
        ax.plot([low, high], [name, name], color=color, linewidth=4, solid_capstyle="round")
        ax.plot(point_scores[name], name, "o", color=color, markeredgecolor="white", markersize=10)
        ax.annotate(f"{point_scores[name]:.2f}", (point_scores[name], name), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.set_ylim(-0.5, len(names) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Score")
    ax.set_title("Test Score ve %95 aralık (145 cümle, 39 tablet)")
    fig.tight_layout()
    plt.show()
