from importlib.machinery import SourceFileLoader

data = SourceFileLoader("policy_data", "03_policy_data.py").load_module()
keyword = SourceFileLoader("keyword_data", "04_keyword_retrieval.py").load_module()
vector = SourceFileLoader("vector_data", "05_vector_retrieval.py").load_module()
rag = SourceFileLoader("rag_data", "06_rag_prompt.py").load_module()
model = SourceFileLoader("model_data", "02_load_model.py").load_module()

TICKETS = model.TICKETS
CHUNKS = data.CHUNKS
POLICY_BY_ID = {chunk["id"]: chunk for chunk in CHUNKS}

build_rag_prompt = rag.build_rag_prompt
GROUNDED_SYSTEM_PROMPT = rag.GROUNDED_SYSTEM_PROMPT
ask_llm = model.ask_llm

question = TICKETS[0]
hits = [POLICY_BY_ID["POL-03"]]
# DEMO: all five policies
# hits = [POLICY_BY_ID["POL-01"]]
# hits = [POLICY_BY_ID["POL-03"]]
# DEMO: wrong evidence

prompt = build_rag_prompt(question, hits)

print(prompt)
print("\nLLM answer:")
print(ask_llm(
    GROUNDED_SYSTEM_PROMPT,
    prompt,
    max_new_tokens=120
))