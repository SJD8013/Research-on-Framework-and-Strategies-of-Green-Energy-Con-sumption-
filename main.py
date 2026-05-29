from __future__ import annotations

from gensim.models import Phrases

from transformers import BertTokenizer, BertModel
import torch
from collections import defaultdict
from pathlib import Path
import numpy as np

from hanshu import (
    load_corpus_srt,
    preprocess_en,
    preprocess_zh,
    build_dictionary_and_bow,
    perplexity_sweep,
    coherence_sweep,
    stability_sweep,
    train_lda,
    get_topic_words,
    doc_topic_freqprob,
    topic_similarity_cosine,
    community_detection_ch,
    community_summary,
    save_results,
)


# -----------------------
# Small helper (optional)
# -----------------------
def load_stopwords_txt(path: str) -> set:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Stopword file not found: {p.resolve()}")
    return set(
        line.strip()
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    )


# -----------------------
# Config
# -----------------------
CORPUS_DIR = "corpus"
OUT_DIR = "outputs"

LANGUAGE = "en"          # "en" or "zh"
SRT_ENCODING = "utf-8"   # 乱码可试 "utf-8-sig" 或 "gbk"

# Dictionary filtering
NO_BELOW = 3
NO_ABOVE = 0.5

# LDA sweep
K_MIN = 2
K_MAX = 20
TEST_SIZE = 0.2
RANDOM_STATE = 42

# LDA training params
PASSES = 10
ITERATIONS = 400

# Topic words for paper-style doc-topic prob
TOPN_TOPIC_WORDS = 20

# Community detection
MIN_COMM = 2
MAX_COMM = None          # None -> min(8, K-1)
LINKAGE = "average"


# -----------------------
# Load corpus
# -----------------------
doc_ids, raw_docs = load_corpus_srt(CORPUS_DIR, encoding=SRT_ENCODING)
print(f"[I] Loaded docs: {len(raw_docs)}")
print(f"[I] Example doc_id: {doc_ids[0]}")
print(f"[I] Example snippet: {raw_docs[0][:200]}")


# -----------------------
# Preprocess
# -----------------------
if LANGUAGE == "en":
    # English stopwords via nltk
    import nltk
    from nltk.corpus import stopwords
    from gensim.models.phrases import Phraser

    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    stop_words_nltk = set(stopwords.words("english"))
    # 中文停用词文件路径（在此文件中，应该是英文的停用词）
    STOPWORDS_ZH_PATH = "D:/YouTube/先验信息/baidu_stopwords.txt"
    stop_words_file = load_stopwords_txt(STOPWORDS_ZH_PATH)

    # 合并停用词
    stop_words = stop_words_nltk.union(stop_words_file)  # 合并nltk和baidu的停用词

    tokenized_docs = [preprocess_en(t, stop_words=stop_words, do_lemmatize=True) for t in raw_docs]
    # ========= 全语料训练 bigram / trigram =========
    bigram = Phrases(tokenized_docs, min_count=5, threshold=10)
    bigram_mod = Phraser(bigram)

    bigram_docs = [bigram_mod[doc] for doc in tokenized_docs]

    trigram = Phrases(bigram_docs, min_count=5, threshold=10)
    trigram_mod = Phraser(trigram)

    tokenized_docs = [trigram_mod[bigram_mod[doc]] for doc in tokenized_docs]

elif LANGUAGE == "zh":
    # Chinese stopwords (you provide a file)
    STOPWORDS_ZH_PATH = "stopwords_zh.txt"
    stop_words = load_stopwords_txt(STOPWORDS_ZH_PATH)
    tokenized_docs = [preprocess_zh(t, stop_words=stop_words, keep_min_len=2) for t in raw_docs]

else:
    raise ValueError("LANGUAGE must be 'en' or 'zh'")


# -----------------------
# Dictionary & BoW
# -----------------------
dictionary, bow_corpus = build_dictionary_and_bow(
    tokenized_docs, no_below=NO_BELOW, no_above=NO_ABOVE
)
print(f"[I] Dictionary size: {len(dictionary)}")


# -----------------------
# LDA: sweep perplexity to pick K
# -----------------------
# perp_df, models = perplexity_sweep(
#     bow_corpus,
#     dictionary,
#     k_min=K_MIN,
#     k_max=K_MAX,
#     test_size=TEST_SIZE,
#     random_state=RANDOM_STATE,
#     passes=PASSES,
#     iterations=ITERATIONS,
# )
# print("[I] Perplexity sweep:\n", perp_df)
#
# best_k = int(perp_df.loc[perp_df["perplexity"].idxmin(), "K"])
# print(f"[I] best_k_by_min_perplexity = {best_k}")
#
# K = best_k   # 你也可以手动设为 10 等
# lda = models[K]
# -----------------------
# LDA: evaluate K by perplexity + coherence + stability
# -----------------------
perp_df, perp_models = perplexity_sweep(
    bow_corpus,
    dictionary,
    k_min=K_MIN,
    k_max=K_MAX,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    passes=PASSES,
    iterations=ITERATIONS,
)

coh_df, coh_models = coherence_sweep(
    bow_corpus,
    tokenized_docs,
    dictionary,
    k_min=K_MIN,
    k_max=K_MAX,
    random_state=RANDOM_STATE,
    passes=PASSES,
    iterations=ITERATIONS,
)

stab_df = stability_sweep(
    bow_corpus,
    tokenized_docs,
    dictionary,
    k_min=K_MIN,
    k_max=K_MAX,
    random_states=[ 42, 84, 168,336,672],
    passes=PASSES,
    iterations=ITERATIONS,
)

print("[I] Perplexity sweep:\n", perp_df)
print("[I] Coherence sweep:\n", coh_df)
print("[I] Stability sweep:\n", stab_df)

# 合并评估表
eval_df = perp_df.merge(coh_df, on="K").merge(stab_df, on="K")

# 候选K：先取 coherence 前3，且稳定性不能太差
top_coh = eval_df.sort_values(["coherence", "coh_mean"], ascending=[False, False]).head(3)
candidate_ks = top_coh["K"].tolist()

print("[I] Candidate Ks by coherence/stability:", candidate_ks)
print("[I] Full evaluation table:\n", eval_df)

# ===== 手动从候选K中选一个 =====
# 建议先打印每个候选K的主题词，再人工定最终K
# FINAL_K = candidate_ks[0]
FINAL_K = 17
print(f"[I] FINAL_K = {FINAL_K}")
lda = train_lda(
    bow_corpus,
    dictionary,
    num_topics=FINAL_K,
    random_state=RANDOM_STATE,
    passes=PASSES,
    iterations=ITERATIONS,
)
# =======================
# Inspect K=12 topic words
# =======================
INSPECT_K = 12
lda_k12 = train_lda(
    bow_corpus,
    dictionary,
    num_topics=INSPECT_K,
    random_state=RANDOM_STATE,
    passes=PASSES,
    iterations=ITERATIONS,
)

topic_words_k12 = get_topic_words(lda_k12, topn=20)

print(f"\n================ K = {INSPECT_K} : TOP20 keywords for each topic ================\n")
for tid, words in enumerate(topic_words_k12):
    print(f"Topic {tid}: {words}")


print("\n================ Candidate topic words ================\n")
for k in candidate_ks:
    print(f"\n########## K = {k} ##########")
    lda_k = coh_models[k]
    topic_words_k = get_topic_words(lda_k, topn=TOPN_TOPIC_WORDS)
    for tid, words in enumerate(topic_words_k):
        print(f"Topic {tid}: {words}")

# -----------------------
# Topic words & doc-topic freqprob (paper-style)
# -----------------------
topic_words = get_topic_words(lda, topn=TOPN_TOPIC_WORDS)
doc_topic = doc_topic_freqprob(tokenized_docs, topic_words)  # (D, K)


# -----------------------
# Topic similarity matrix
# -----------------------
sim = topic_similarity_cosine(doc_topic)  # (K, K)
print(f"[I] topic similarity matrix shape: {sim.shape}")


# -----------------------
# Community detection (hierarchical + CH)
# -----------------------
best_c, best_ch, labels = community_detection_ch(
    doc_topic, min_c=MIN_COMM, max_c=MAX_COMM, linkage=LINKAGE
)
print(f"[I] best_num_communities={best_c}, best_CH={best_ch:.4f}")
print("[I] topic->community:", list(enumerate(labels.tolist())))


# -----------------------
# Summarize for frame naming
# -----------------------
summary = community_summary(
    labels=labels,
    topic_words=topic_words,
    doc_ids=doc_ids,
    doc_topic_mat=doc_topic,
    topn_words_show=12,
    topk_docs=3,
)

for comm_id, comm in summary.items():
    print("\n==== Community", comm_id, "====")
    for item in comm["topics"]:
        print(f"Topic {item['topic_id']} keywords: {item['keywords']}")
        print(f"  top_docs: {item['top_docs']}")


# -----------------------
# Save outputs
# -----------------------
save_results(
    out_dir=OUT_DIR,
    perplexity_df=perp_df,
    lda=lda,
    topic_words=topic_words,
    sim=sim,
    labels=labels,
    summary=summary,
)
print(f"[I] Saved outputs to: {Path(OUT_DIR).resolve()}")