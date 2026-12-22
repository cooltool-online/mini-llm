"""Holt etwa 20 MB Text aus der deutschen Wikipedia und speichert ihn als korpus.txt.
Lädt dafür eine einzelne Datei herunter (mit Fortschrittsbalken)."""
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

REPO = "wikimedia/wikipedia"
ZIEL = 20_000_000

print("Suche Datei ...", flush=True)
name = sorted(f for f in list_repo_files(REPO, repo_type="dataset")
              if f.startswith("20231101.de/") and f.endswith(".parquet"))[0]
print(f"Lade {name} (kann mehrere hundert MB groß sein) ...", flush=True)
pfad = hf_hub_download(REPO, name, repo_type="dataset")

groesse = 0
with open("korpus.txt", "wb") as f:
    for stapel in pq.ParquetFile(pfad).iter_batches(batch_size=500, columns=["text"]):
        for text in stapel.column("text").to_pylist():
            block = (text.strip() + "\n\n").encode("utf-8")
            f.write(block)
            groesse += len(block)
            if groesse >= ZIEL:
                break
        print(f"{groesse / 1e6:.1f} MB", flush=True)
        if groesse >= ZIEL:
            break
print("Fertig: korpus.txt")
