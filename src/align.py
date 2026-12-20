"""Sentence-level alignment and tablet-based train/val splitting for Akkadian data."""

import re
import numpy as np
import pandas as pd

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


if __name__ == "__main__":
    trn_clean, trn_full, val = build_sentence_datasets()
    print(f"sent_train_clean.csv : {len(trn_clean)} cümle ({trn_clean['doc_id'].nunique()} tablet)")
    print(f"sent_train_full.csv  : {len(trn_full)} cümle ({trn_full['doc_id'].nunique()} tablet)")
    print(f"sent_val.csv         : {len(val)} cümle ({val['doc_id'].nunique()} tablet)")
    print(f"Ortak tablet (sızıntı): {len(set(trn_full['doc_id']) & set(val['doc_id']))}")