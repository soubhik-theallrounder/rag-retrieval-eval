from rag_eval import BM25, chunk_sentences, evaluate

policy = (
    "Returns are accepted within thirty days. Items must be unused and in original packaging. "
    "Refunds go back to the original payment method. Refunds take five to seven working days. "
    "Shipping is free above 999 rupees. Orders ship within two days. International orders take longer. "
    "To reset a password use the link on the sign in page. The link expires after one hour. "
    "Support is available on weekdays from nine to six."
)
for size in (1, 3, 5):
    chunks = chunk_sentences(policy, per_chunk=size)
    idx = BM25(chunks)
    # which chunk holds the answer depends on how we cut, so find it by keyword
    def holder(word):
        return {i for i, c in enumerate(chunks) if word in c.lower()}
    cases = [
        ("how long do refunds take", holder("five to seven")),
        ("when does the password link expire", holder("expires after one hour")),
        ("is shipping free", holder("free above")),
    ]
    print(size, "sentences per chunk:", {k: round(v, 2) for k, v in evaluate(idx, cases, k=1).items()})
