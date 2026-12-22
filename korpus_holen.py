"""Holt etwa 20 MB Text aus der deutschen Wikipedia und speichert ihn als korpus.txt."""
from datasets import load_dataset

ZIEL = 20_000_000
groesse = 0
artikel = load_dataset("wikimedia/wikipedia", "20231101.de", split="train", streaming=True)
with open("korpus.txt", "wb") as f:
    for a in artikel:
        block = (a["text"].strip() + "\n\n").encode("utf-8")
        f.write(block)
        groesse += len(block)
        if groesse >= ZIEL:
            break
print(f"korpus.txt: {groesse / 1e6:.1f} MB")
