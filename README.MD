# Mini

Ein winziger deutscher Chatbot zum Basteln, trainiert ohne Grafikkarte.

| Variante | Skripte | Was passiert |
|---|---|---|
| Von null | `vonnull.py` | Eigener kleiner Transformer (ein Token = ein Byte), startet mit Zufallsgewichten |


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
Mit `pip install huggingface_hub pyarrow && python korpus_holen.py` bekommst du etwa 20 MB
deutsche Wikipedia (Lizenz: CC BY-SA). Ohne `daten.jsonl` lernt es nur aus
dem Korpus, dann `python vonnull.py weiter` benutzen. Nach Zeit trainieren:

    MINUTEN=90 python vonnull.py train

## Auf GitHub trainieren

1. Alle Dateien samt `.github/` in ein Repository pushen.
2. Reiter **Actions** > **Mini trainieren** > **Run workflow**.
3. Nach dem Lauf das Artefakt `mini-modell` herunterladen, entpacken und
   `vonnull.pt` in diesen Ordner legen.
4. `python vonnull.py chat` (ohne `daten.jsonl`: `weiter`)

Jeder Lauf beginnt wieder bei null. In öffentlichen Repositories sind die
Standard-Runner kostenlos, private verbrauchen das Kontingent.



## Ohne fremdes Modell, aber brauchbarer

    python3 mini.py

Sucht die ähnlichste bekannte Frage in `daten.jsonl`, rechnet selbst und lernt
neue Antworten, wenn du sie ihm sagst. Braucht keine Pakete und kein Training.

## Grenzen

Mini erfindet Dinge und versteht wenig. Nicht für wichtige Fragen benutzen.
