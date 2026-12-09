from importlib.machinery import SourceFileLoader

data = SourceFileLoader("policy_data", "03_policy_data.py").load_module()
keyword = SourceFileLoader("keyword_data", "04_keyword_retrieval.py").load_module()
vector = SourceFileLoader("vector_data", "05_vector_retrieval.py").load_module()
model = SourceFileLoader("model_data", "02_load_model.py").load_module()

CHUNKS = data.CHUNKS
TICKETS = model.TICKETS
keyword_retrieve = keyword.keyword_retrieve
vector_retrieve = vector.vector_retrieve
VECTOR_INDEX = vector.VECTOR_INDEX
ask_llm = model.ask_llm

GROUNDED_SYSTEM_PROMPT = """You are an AcmeCloud support assistant.
Use only the supplied policy excerpts to answer the customer's question.
Explain relevant rules directly, including their conditions and deadlines.
If customer details are missing, explain eligibility conditionally using 'if'; do not assume eligibility.
If only part of the question is covered, answer that part and identify what is missing.
If no relevant rule is supplied, explain what information is unavailable.
Cite policy IDs in square brackets. Do not invent facts or procedures.
Keep the answer concise.
"""

def build_rag_prompt(ticket, retrieved_chunks):
    context = "\n\n".join(c["text"] for c in retrieved_chunks)
    context = context or "(No policy excerpts retrieved.)"
    return f"Policy excerpts:\n{context}\n\nCustomer ticket:\n{ticket}"

TOP_K = 2
SHOW_EVIDENCE = False
EXPECTED = ["POL-01", "POL-01", "POL-03"]

for i, (question, expected) in enumerate(zip(TICKETS, EXPECTED), 1):
    print("\n" + "=" * 72)
    print(f"TICKET {i}: {question}")

    for label, hits in [
        ("Keyword", keyword_retrieve(question, CHUNKS, TOP_K)),
        ("Vector", vector_retrieve(question, VECTOR_INDEX, TOP_K))
    ]:
        ids = [h["id"] for h in hits]

        print("-" * 72)
        print(
            f"{label} | Retrieved: {ids or 'No match'} "
            f"| Expected policy present: {expected in ids}"
        )

        if SHOW_EVIDENCE:
            for hit in hits:
                print(hit["text"])

        print("LLM answer:")
        print(
            ask_llm(
                GROUNDED_SYSTEM_PROMPT,
                build_rag_prompt(question, hits),
                max_new_tokens=120
            )
        )