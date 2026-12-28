"""Sentence-level alignment and tablet-based train/val splitting for Akkadian data."""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .data import clean_akkadian_text, clean_translation

_NUM_RE = re.compile(r"^[\d.]+$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def align_fuzzy(doc_id: str, train_df: pd.DataFrame, sent_df: pd.DataFrame, window: int = 15) -> pd.DataFrame:
    """Align a single tablet's transliteration to OARE sentence boundaries with cumulative offset tracking."""
    doc = train_df[train_df["oare_id"] == doc_id].iloc[0]
    toks = str(doc["transliteration"]).split()
    s = (
        sent_df[sent_df["text_uuid"] == doc_id]
        .sort_values("first_word_number")
        .reset_index(drop=True)
    )

    starts, prev, last_d = [], -1, 0
    for _, r in s.iterrows():
        guess = int(r["first_word_number"]) - 1
        target = r["first_word_spelling"]
        best = None
        order = [last_d - e for e in range(0, window + 1)] + [last_d + 1, last_d + 2]
        for d in order:
            i = guess + d
            if prev < i < len(toks) and toks[i] == target:
                best, new_d = i, d
                break
        starts.append(best)
        if best is not None:
            prev, last_d = best, new_d

    rows = []
    for k, a in enumerate(starts):
        if a is None:
            continue
        if k + 1 < len(starts) and starts[k + 1] is None:
            continue
        nxt = starts[k + 1] if k + 1 < len(starts) else len(toks)
        rows.append({
            "doc_id": doc_id,
            "start": a + 1,
            "kaynak": " ".join(toks[a:nxt]),
            "hedef": s.loc[k, "translation"],
            "source": "oare_aligned",
        })
    return pd.DataFrame(rows)


def shift_trailing_numbers(df: pd.DataFrame) -> pd.DataFrame:
    """Move trailing numeric tokens to the start of the next sentence within the same tablet."""
    df = df.sort_values(["doc_id", "start"]).reset_index(drop=True)
    toks = df["kaynak"].str.split().tolist()
    for i in range(len(df) - 1):
        if df.loc[i, "doc_id"] != df.loc[i + 1, "doc_id"]:
            continue
        carry = []
        while len(toks[i]) > 1 and _NUM_RE.match(toks[i][-1]):
            carry.insert(0, toks[i].pop())
        toks[i + 1] = carry + toks[i + 1]
    df["kaynak"] = [" ".join(t) for t in toks]
    return df


def filter_sentence_pairs(df: pd.DataFrame, min_ratio: float = 0.4, max_ratio: float = 4.0) -> pd.DataFrame:
    """Drop empty, noisy, or extreme length-ratio sentence pairs."""
    df = df[df["kaynak"].str.len() > 0].copy()
    df = df[
        df["hedef"].notna()
        & ~df["hedef"].str.contains("no translation", na=False)
        & (df["hedef"].str.split().str.len() >= 2)
        & ~df["hedef"].str.fullmatch(r"[\d\s.,/]+", na=False)
        & (df["hedef"].str.count(r"\[") <= 1)
    ].copy()
    df["r"] = df["hedef"].str.split().str.len() / df["kaynak"].str.split().str.len()
    return df[(df["r"] > min_ratio) & (df["r"] < max_ratio)].copy()


def proportional_split_doc(doc_row: pd.Series) -> list[dict]:
    """Split a document without OARE sentence boundaries proportionally by English sentence lengths."""
    src_toks = str(doc_row["transliteration"]).split()
    tgt_text = str(doc_row["translation"]).strip()
    if not src_toks or not tgt_text:
        return []

    doc_ratio = len(tgt_text.split()) / len(src_toks)
    if doc_ratio > 2.5 or doc_ratio < 0.4:
        return []

    tgt_sents = [s.strip() for s in _SENT_SPLIT_RE.split(tgt_text) if len(s.strip().split()) >= 2]
    if not tgt_sents:
        return []

    weights = [len(s.split()) for s in tgt_sents]
    total_w = sum(weights)
    n_src = len(src_toks)

    rows, cur = [], 0
    for idx, (ts, w) in enumerate(zip(tgt_sents, weights)):
        if idx == len(tgt_sents) - 1:
            end = n_src
        else:
            share = max(1, round(n_src * (w / total_w)))
            end = min(n_src, cur + share)
        src_chunk = " ".join(src_toks[cur:end])
        cur = end
        if src_chunk:
            rows.append({
                "doc_id": doc_row["oare_id"],
                "start": idx + 1,
                "kaynak": src_chunk,
                "hedef": ts,
                "source": "proportional_split",
            })
    return rows


def build_sentence_datasets(
    train_path: str = "data/train.csv",
    sent_path: str = "data/Sentences_Oare_FirstWord_LinNum.csv",
    out_dir: str = "data",
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build and save tablet-disjoint sentence-level train (clean/full) and validation datasets."""
    train_df = pd.read_csv(train_path)
    sent_df = pd.read_csv(sent_path)

    common = sorted(set(train_df["oare_id"]) & set(sent_df["text_uuid"]))
    rest_ids = sorted(set(train_df["oare_id"]) - set(common))

    clean_aligned = pd.concat([align_fuzzy(d, train_df, sent_df) for d in common], ignore_index=True)
    clean_aligned = shift_trailing_numbers(clean_aligned)
    clean_aligned = filter_sentence_pairs(clean_aligned)

    docs = np.array(sorted(clean_aligned["doc_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(docs)
    val_docs = set(docs[: int(len(docs) * val_ratio)])

    val_df = clean_aligned[clean_aligned["doc_id"].isin(val_docs)].reset_index(drop=True)
    trn_clean_df = clean_aligned[~clean_aligned["doc_id"].isin(val_docs)].reset_index(drop=True)

    rest_rows = []
    for _, row in train_df[train_df["oare_id"].isin(rest_ids)].iterrows():
        rest_rows.extend(proportional_split_doc(row))
    rest_pairs = filter_sentence_pairs(pd.DataFrame(rest_rows))
    trn_full_df = pd.concat([trn_clean_df, rest_pairs], ignore_index=True)

    cols = ["doc_id", "kaynak", "hedef", "source"]
    val_df[cols].to_csv(f"{out_dir}/sent_val.csv", index=False, encoding="utf-8")
    trn_clean_df[cols].to_csv(f"{out_dir}/sent_train_clean.csv", index=False, encoding="utf-8")
    trn_full_df[cols].to_csv(f"{out_dir}/sent_train_full.csv", index=False, encoding="utf-8")

    return trn_clean_df, trn_full_df, val_df


# --------------------------------------------------------------------------
# Ek veri: train.csv'de olmayan, ama published_texts.csv'de transliterasyonu bulunan tabletler
# --------------------------------------------------------------------------
PAIR_COLS = ["doc_id", "kaynak", "hedef", "source"]


def align_tablets(texts: pd.DataFrame, sentences: pd.DataFrame, source: str) -> pd.DataFrame:
    """Ortak tabletleri temizlenmiş metin üzerinde cümlelere böler.

    İki tarafta da clean_akkadian_text uygulanır; böylece ilk kelime eşleşmesi
    yazım farklarına (ḫ/h, alt simge rakam) takılmaz.
    """
    ids = sorted(set(texts["oare_id"]) & set(sentences["text_uuid"]))
    texts = texts[texts["oare_id"].isin(ids)].drop_duplicates("oare_id").copy()
    sentences = sentences[sentences["text_uuid"].isin(ids)].copy()
    texts["transliteration"] = texts["transliteration"].map(clean_akkadian_text)
    sentences["first_word_spelling"] = sentences["first_word_spelling"].map(clean_akkadian_text)

    pairs = pd.concat([align_fuzzy(i, texts, sentences) for i in ids], ignore_index=True)
    pairs = filter_sentence_pairs(shift_trailing_numbers(pairs))
    pairs["source"] = source
    return pairs[PAIR_COLS].reset_index(drop=True)


# Ek tabletlerin bir kısmının çevirisi Almanca; hedef dil İngilizce olduğu için ayıklanırlar.
_ENGLISH_WORDS = frozenset(
    "the of to and a in is his he will for from i you my your has have they that not with as by it if we "
    "her she their son him are was at on per owes witnessed say send gave this me silver year month week".split()
)
_GERMAN_WORDS = frozenset(
    "der die das und des dem den ich nicht ist hat ein eine zu von mit für auf wir ihr sie er es wird im "
    "dich mir dir mein dein siegel sohn silber".split()
)


def is_english(text: str) -> bool:
    """Sık Almanca kelimeler sık İngilizce kelimelerden fazlaysa False döndürür."""
    words = re.findall(r"[^\W\d_]+", str(text).lower())
    return sum(w in _GERMAN_WORDS for w in words) <= sum(w in _ENGLISH_WORDS for w in words)


def similar_tablets(texts: pd.DataFrame, held_out_ids: set, threshold: float = 0.9) -> set:
    """held_out_ids içindeki bir tablete neredeyse aynı olan diğer tabletlerin id'leri."""
    texts = texts.drop_duplicates("oare_id")
    is_held = texts["oare_id"].isin(held_out_ids).to_numpy()
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit_transform(
        texts["transliteration"].map(clean_akkadian_text)
    )
    similarity = linear_kernel(matrix[~is_held], matrix[is_held]).max(axis=1)
    return set(texts["oare_id"].to_numpy()[~is_held][similarity >= threshold])


def build_nmt_datasets(data_dir: str = "data", dev_tablets: int = 80, seed: int = 42) -> dict:
    """Assignment 2 eğitim kümelerini, dev ve held-out test kümesini döndürür.

    test    : build_sentence_datasets'in 39 tabletlik kümesi; yalnızca son ölçümde kullanılır
    dev     : ek tabletlerden rastgele seçilir; epoch ve ayar seçimi burada yapılır
    clean   : train.csv tabletlerinden hizalanan cümleler
    aligned : clean + published_texts.csv'den hizalanan ek cümleler
    full    : aligned + orantılı bölünen (gürültülü) train.csv belgeleri
    """
    trn_clean, trn_full, test = build_sentence_datasets(
        f"{data_dir}/train.csv", f"{data_dir}/Sentences_Oare_FirstWord_LinNum.csv", data_dir
    )
    train_docs = pd.read_csv(f"{data_dir}/train.csv")[["oare_id", "transliteration"]]
    sentences = pd.read_csv(f"{data_dir}/Sentences_Oare_FirstWord_LinNum.csv")
    published = pd.read_csv(
        f"{data_dir}/published_texts.csv", usecols=["oare_id", "transliteration"]
    ).dropna()
    published = published[~published["oare_id"].isin(set(train_docs["oare_id"]))]

    extra = align_tablets(published, sentences, source="published_aligned")
    tablets = np.array(sorted(extra["doc_id"].unique()))
    np.random.default_rng(seed).shuffle(tablets)
    dev_ids = set(tablets[:dev_tablets])
    dev = extra[extra["doc_id"].isin(dev_ids)]
    extra = extra[~extra["doc_id"].isin(dev_ids)]

    clean = trn_clean[PAIR_COLS]
    proportional = trn_full.loc[trn_full["source"] == "proportional_split", PAIR_COLS]
    sets = {
        "clean": clean,
        "aligned": pd.concat([clean, extra], ignore_index=True),
        "full": pd.concat([clean, extra, proportional], ignore_index=True),
        "dev": dev,
        "test": test[PAIR_COLS],
    }

    # Kaynak metin testle aynı yazıma iner; çeviride yalnızca Unicode ve boşluk düzeltilir.
    for name, df in sets.items():
        df = df.copy()
        df["kaynak"] = df["kaynak"].map(clean_akkadian_text)
        df["hedef"] = df["hedef"].map(clean_translation)
        keep = (df["kaynak"] != "") & (df["hedef"] != "") & df["hedef"].map(is_english)
        sets[name] = df[keep].reset_index(drop=True)

    # Sızıntı önlemi: dev/test tabletlerinin kopyaları ve birebir aynı cümle çiftleri eğitimden çıkar.
    held_ids = dev_ids | set(test["doc_id"])
    copies = similar_tablets(pd.concat([train_docs, published]), held_ids)
    held_pairs = {pair for name in ("dev", "test") for pair in zip(sets[name]["kaynak"], sets[name]["hedef"])}
    for name in ("clean", "aligned", "full"):
        df = sets[name]
        leaked = df["doc_id"].isin(copies | held_ids) | np.array(
            [p in held_pairs for p in zip(df["kaynak"], df["hedef"])]
        )
        sets[name] = df[~leaked].drop_duplicates(["kaynak", "hedef"]).reset_index(drop=True)
    return sets


if __name__ == "__main__":
    trn_clean, trn_full, val = build_sentence_datasets()
    print(f"sent_train_clean.csv : {len(trn_clean)} cümle ({trn_clean['doc_id'].nunique()} tablet)")
    print(f"sent_train_full.csv  : {len(trn_full)} cümle ({trn_full['doc_id'].nunique()} tablet)")
    print(f"sent_val.csv         : {len(val)} cümle ({val['doc_id'].nunique()} tablet)")
    print(f"Ortak tablet (sızıntı): {len(set(trn_full['doc_id']) & set(val['doc_id']))}")
