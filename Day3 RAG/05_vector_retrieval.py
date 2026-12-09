
from sentence_transformers import SentenceTransformer
from importlib.machinery import SourceFileLoader

# Load policy chunks from the previous file
policy_data = SourceFileLoader(
    "policy_data", "03_policy_data.py"
).load_module()

CHUNKS = policy_data.CHUNKS

# Load keyword retrieval function
keyword_data = SourceFileLoader(
    "keyword_data", "04_keyword_retrieval.py"
).load_module()

keyword_retrieve = keyword_data.keyword_retrieve

# Customer tickets
TICKETS = [
    "I was charged twice. Can I get the duplicate charge refunded?",
    "Two identical transactions hit my card yesterday. How do I get my money back?",
    "My account locked after entering the wrong password 5 times. How long until it unlocks?"
]

# Load embedding model
embedder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

def build_vector_index(chunks):
    rows = tuple(dict(chunk) for chunk in chunks)

    vectors = embedder.encode(
        [row["text"] for row in rows],
        normalize_embeddings=True
    )

    return rows, vectors


# Build vector index
VECTOR_INDEX = build_vector_index(CHUNKS)


def vector_retrieve(query, index, top_k=1):
    rows, vectors = index

    query_vector = embedder.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = vectors @ query_vector

    order = sorted(
        range(len(rows)),
        key=lambda i: (-float(scores[i]), rows[i]["id"])
    )

    return [
        {**rows[i], "score": float(scores[i])}
        for i in order[:top_k]
    ]


def compare_retrieval(top_k):
    for i, question in enumerate(TICKETS, start=1):

        keyword = keyword_retrieve(
            question, CHUNKS, top_k
        )

        vector = vector_retrieve(
            question, VECTOR_INDEX, top_k
        )

        print(f"\nT{i}: {question}")

        print(
            "  Keyword:",
            [(h["id"], h["matched_words"]) for h in keyword]
            or "No keyword match"
        )

        print(
            "  Vector: ",
            [(h["id"], round(h["score"], 3)) for h in vector]
        )


compare_retrieval(top_k=1)
