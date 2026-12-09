
import re

STOP_WORDS = set(
    "i was can get the a an to for of in on is are and or my me it be".split()
)

def tokenize(text: str) -> set[str]:
    """
    Converts text into lowercase unique keywords.
    Removes punctuation and common filler words.
    """
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return set(words) - STOP_WORDS


def keyword_retrieve(
    query: str, chunks: list[dict], top_k: int = 2
) -> list[dict]:
    """
    Finds policy chunks using exact keyword matching.
    """
    query_terms = tokenize(query)
    hits = []

    for chunk in chunks:
        matched = sorted(query_terms & tokenize(chunk["text"]))

        if matched:
            hits.append({
                **chunk,
                "score": len(matched),
                "matched_words": matched
            })

    return sorted(
        hits,
        key=lambda row: (-row["score"], row["id"])
    )[:top_k]


# Three limitations of simple keyword retrieval:
# 1. Does not understand synonyms.
# 2. Gives equal weight to all matching words.
# 3. Longer chunks may get more matches.
from importlib.machinery import SourceFileLoader

policy_data = SourceFileLoader(
    "policy_data", "03_policy_data.py"
).load_module()

CHUNKS = policy_data.CHUNKS

query = "I was charged twice. Can I get the duplicate charge refunded?"

results = keyword_retrieve(query, CHUNKS, top_k=2)

print("\n=== KEYWORD RETRIEVAL RESULTS ===")

for result in results:
    print("Policy:", result["id"])
    print("Score:", result["score"])
    print("Matched words:", result["matched_words"])
    print("Text:", result["text"])
    print("-" * 50)