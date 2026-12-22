# Mini

Ein winziger deutscher Chatbot zum Basteln, trainiert ohne Grafikkarte.

| Variante | Skripte | Was passiert |
|---|---|---|
| Von null | `vonnull.py` | Eigener kleiner Transformer (ein Token = ein Byte), startet mit Zufallsgewichten |
| Mit Basismodell | `train.py`, `chat.py` | Gemma 3 270M wird auf den Stil von Mini nachtrainiert |

Die Beispielgespräche stehen in `daten.jsonl`.

## Einrichten (Debian 13)

    sudo apt install python3-venv
    python3 -m venv .venv
    . .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu

## Von null

    python vonnull.py train
    python vonnull.py chat

Liegt eine `korpus.txt` (UTF-8) im Ordner, lernt das Modell zuerst daraus.
Mit `pip install datasets && python korpus_holen.py` bekommst du etwa 20 MB
deutsche Wikipedia (Lizenz: CC BY-SA). Nach Zeit trainieren:

    MINUTEN=90 python vonnull.py train

## Auf GitHub trainieren

1. Alle Dateien samt `.github/` in ein Repository pushen.
2. Reiter **Actions** > **Mini trainieren** > **Run workflow**.
3. Nach dem Lauf das Artefakt `mini-modell` herunterladen, entpacken und
   `vonnull.pt` in diesen Ordner legen.
4. `python vonnull.py chat`

Jeder Lauf beginnt wieder bei null. In öffentlichen Repositories sind die
Standard-Runner kostenlos, private verbrauchen das Kontingent.

## Mit Basismodell

    pip install transformers huggingface_hub

Auf https://huggingface.co/google/gemma-3-270m-it die Bedingungen akzeptieren,
`hf auth login` ausführen, dann:

    python train.py
    python chat.py

## Schlauer, ohne Training

Auf https://huggingface.co/google/gemma-3-1b-it die Bedingungen akzeptieren, dann:

    python chat.py google/gemma-3-1b-it

## Ohne fremdes Modell, aber brauchbarer

    python3 mini.py

Sucht die ähnlichste bekannte Frage in `daten.jsonl`, rechnet selbst und lernt
neue Antworten, wenn du sie ihm sagst. Braucht keine Pakete und kein Training.

## Grenzen

Mini erfindet Dinge und versteht wenig. Nicht für wichtige Fragen benutzen.
