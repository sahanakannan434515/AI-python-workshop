
RAW_POLICY_DOC = """
[POL-01] Duplicate Charges:
If a customer is billed more than once for the same invoice due to a payment gateway retry, AcmeCloud refunds 100% of the duplicate transaction. Customers must report duplicate charges within 14 calendar days of the transaction date. Approved duplicate refunds are issued strictly to the original payment method within 5 business days.

[POL-02] Standard Subscription Refunds:
Monthly and annual subscription fees are non-refundable once the billing cycle has started, except where required by local consumer law or in the case of a verified duplicate charge under POL-01.

[POL-03] Account Lockouts & Login Codes:
Accounts lock automatically after 5 failed sign-in attempts. Lockouts expire automatically after 30 minutes, or support can trigger an immediate password reset link to the verified primary email address.

[POL-04] Downgrades & Plan Changes:
Downgrading from Pro to Starter takes effect at the end of the current billing cycle. Partial-month credits are not issued for unused days after a downgrade.

[POL-05] Tax & VAT Adjustments:
If a business VAT ID was added after an invoice was paid, AcmeCloud can issue a tax credit note within 30 days of payment, applied toward future invoices rather than a cash refund.
"""

# 1. Naive fixed-character chunking
CHUNK_SIZE = 180

naive_chunks = [
    RAW_POLICY_DOC[i:i + CHUNK_SIZE]
    for i in range(0, len(RAW_POLICY_DOC), CHUNK_SIZE)
]

print(f"=== NAIVE FIXED CHUNKING ({CHUNK_SIZE} chars) ===")

for idx, c in enumerate(naive_chunks[:3], 1):
    print(f"Chunk {idx}: {repr(c)}\n")

# 2. Section-aware chunking
CHUNKS = [
    {
        "id": block.split("]")[0][1:],
        "title": block.splitlines()[0],
        "text": block
    }
    for block in RAW_POLICY_DOC.strip().split("\n\n")
]

print("=== SECTION-AWARE CHUNKS ===")

for c in CHUNKS:
    print(f"{c['id']} -> {len(c['text'])} chars | {c['title']}")

print("\n=== COMPLETE POL-01 ===")
print(CHUNKS[0]["text"])
