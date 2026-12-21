"""Where does the reranker's time go? Times the cross-encoder ALONE, on real
chunks from the index, for each device / precision / number of pairs.

    python scripts/profile_reranker.py

Each setting runs 2 warm-up calls, then 5 timed calls; the median is printed.
Tokenisation (text -> token ids) is timed separately from the model itself.
"""
import statistics
import time

import torch
from sentence_transformers import CrossEncoder

from travel_assistant.ingest.index import collection_name, get_client
from travel_assistant.retrieval.retriever import RERANKER_MODEL

QUERY = "KSRTC bus kal raat 10 baje hai, aaj raat 11 baje cancel karu to kitna paisa milega?"
points, _ = get_client().scroll(collection_name("bge-m3"), limit=30, with_payload=True)
texts = [p.payload["text"] for p in points]


def median_ms(fn, warmup=2, runs=5):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if torch.backends.mps.is_available():
            torch.mps.synchronize()          # wait until the GPU has really finished
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
print(f"{'device':<6}{'precision':<10}{'pairs':>6}{'tokenise ms':>13}{'predict ms':>12}")
for device in devices:
    for fp16 in (False, True):
        if fp16 and device == "cpu":
            continue                         # half precision is not faster on CPU
        model = CrossEncoder(RERANKER_MODEL, max_length=512, device=device)
        if fp16:
            model.half()
        for n in (16, 30):
            pairs = [(QUERY, t) for t in texts[:n]]
            tok = median_ms(lambda: model.tokenizer([q for q, _ in pairs], [t for _, t in pairs],
                                                    padding=True, truncation=True,
                                                    max_length=512))
            pred = median_ms(lambda: model.predict(pairs, batch_size=32,
                                                   show_progress_bar=False))
            print(f"{device:<6}{'fp16' if fp16 else 'fp32':<10}{n:>6}{tok:>13.0f}{pred:>12.0f}")
        del model