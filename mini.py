"""Mini ohne fremdes Modell: sucht zur Frage die ähnlichste bekannte Frage.
Kann rechnen, sagt wenn er etwas nicht weiß und lässt sich Neues beibringen.
Braucht nur Python, keine Pakete."""
import ast, difflib, json, math, operator, re
from collections import Counter

DATEI = "daten.jsonl"
SCHWELLE = 0.4  # höher = vorsichtiger, niedriger = rät öfter
FUELLWOERTER = set("was wer wie wo warum ist sind bist bin der die das ein eine einen mir mich dir dich du ich er es "
                   "und oder von mit für auf in im zu mal bitte denn eigentlich kannst kann soll mein meine".split())
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def merkmale(text):
    """Wörter und Buchstaben-Dreiergruppen, damit Tippfehler wenig stören."""
    woerter = re.findall(r"\w+", text.casefold())
    m = Counter(woerter)
    for w in woerter:
        w = f" {w} "
        m.update(w[i:i + 3] for i in range(len(w) - 2))
    return m


def passt(frage, bekannt):
    """Jedes wichtige Wort der Frage muss (ungefähr) auch in der bekannten Frage stehen."""
    andere = re.findall(r"\w+", bekannt.casefold())
    return all(difflib.get_close_matches(w, andere, n=1, cutoff=0.75)
               for w in re.findall(r"\w+", frage.casefold()) if w not in FUELLWOERTER)


def laden():
    with open(DATEI, encoding="utf-8") as f:
        return [tuple(x["content"] for x in json.loads(z)["messages"]) for z in f if z.strip()]


def finde(frage, paare):
    alle = [merkmale(f) for f, _ in paare]
    df = Counter(k for m in alle for k in m)

    def vektor(m):  # seltene Merkmale zählen mehr (TF-IDF)
        v = {k: n * (math.log((1 + len(alle)) / (1 + df[k])) + 1) for k, n in m.items()}
        laenge = math.sqrt(sum(x * x for x in v.values())) or 1
        return {k: x / laenge for k, x in v.items()}

    q = vektor(merkmale(frage))
    werte = [sum(x * q.get(k, 0) for k, x in vektor(m).items()) for m in alle]
    for i in sorted(range(len(werte)), key=werte.__getitem__, reverse=True):
        if werte[i] < SCHWELLE:
            break
        if passt(frage, paare[i][0]):
            return paare[i][1]
    return None


def rechne(frage):
    t = frage.lower().replace("mal", "*").replace("plus", "+").replace("minus", "-")
    t = t.replace("geteilt durch", "/").replace(",", ".")
    treffer = re.search(r"[(\s]*\d[\d.\s()]*(?:[-+*/][\s()]*\d[\d.\s()]*)+", t)
    if not treffer:
        return None

    def wert(k):
        if isinstance(k, ast.Constant):
            return k.value
        if isinstance(k, ast.BinOp) and type(k.op) in OPS:
            return OPS[type(k.op)](wert(k.left), wert(k.right))
        raise ValueError

    try:
        return f"Das ergibt {wert(ast.parse(treffer.group().strip(), mode='eval').body):.10g}."
    except ZeroDivisionError:
        return "Durch null kann man nicht teilen."
    except (SyntaxError, ValueError, OverflowError):
        return None


def main():
    paare = laden()
    print("Mini ist bereit. 'ende' beendet.")
    while True:
        try:
            frage = input("\nDu: ").strip()
            if frage == "ende":
                break
            if not frage:
                continue
            antwort = rechne(frage)
            if not antwort:
                antwort = finde(frage, paare)
                if not antwort:
                    print("Mini: Das weiß ich noch nicht. Was soll ich darauf antworten? (Enter = überspringen)")
                    neu = input("Antwort: ").strip()
                    if neu:
                        paare.append((frage, neu))
                        eintrag = {"messages": [{"role": "user", "content": frage},
                                                {"role": "assistant", "content": neu}]}
                        with open(DATEI, "a", encoding="utf-8") as f:
                            f.write(json.dumps(eintrag, ensure_ascii=False) + "\n")
                        print("Mini: Gemerkt!")
                    continue
            print("Mini:", antwort)
        except (EOFError, KeyboardInterrupt):
            break


if __name__ == "__main__":
    main()
