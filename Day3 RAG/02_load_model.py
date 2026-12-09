
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HAS_GPU = torch.cuda.is_available()

MODEL_ID = (
    "Qwen/Qwen2.5-3B-Instruct"
    if HAS_GPU
    else "Qwen/Qwen2.5-1.5B-Instruct"
)

print(f"Device: {'GPU' if HAS_GPU else 'CPU'}")
print(f"Loading {MODEL_ID}...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if HAS_GPU else torch.float32,
    device_map="auto"
)

def ask_llm(system_prompt: str, user_prompt: str,
            max_new_tokens: int = 220) -> str:

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        [text],
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_ids = output_ids[0][inputs.input_ids.shape[1]:]

    reply = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    return reply

print("Model ready!")

TICKETS = [
    "I was charged twice. Can I get the duplicate charge refunded?",
    "Two identical transactions hit my card yesterday. How do I get my money back?",
    "My account locked after entering the wrong password 5 times. How long until it unlocks?"
]

# Run the No-RAG baseline on the first ticket
PRIMARY_TICKET = TICKETS[0]

baseline_system = (
    "You are a helpful customer support agent for AcmeCloud. "
    "Answer the customer's billing question clearly and concisely."
)

baseline_reply = ask_llm(baseline_system, PRIMARY_TICKET)

print("TICKET:", PRIMARY_TICKET)
print("-" * 60)
print("BOT REPLY (NO RAG):\n")
print(baseline_reply)
