"""Mini-Chatbot ganz von null: eigener Transformer, ein Token = ein Byte.
  python vonnull.py train   (nutzt daten.jsonl und, falls vorhanden, korpus.txt)
  python vonnull.py chat
  python vonnull.py weiter  (setzt Satzanfänge fort, wenn ohne daten.jsonl trainiert)
Mit MINUTEN=90 wird nach Zeit statt nach Schritten trainiert.
"""
import json, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

CTX, DIM, KOEPFE, SCHICHTEN = 192, 128, 4, 4
SCHRITTE_KORPUS, SCHRITTE_CHAT, BATCH = 5000, 1500, 32
ENDE = 0  # Byte 0 trennt Gespräche
DATEI = "vonnull.pt"
torch.set_num_threads(6)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv, self.aus = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.mlp = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, KOEPFE, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # nur nach links schauen
        x = x + self.aus(a.transpose(1, 2).reshape(B, T, DIM))
        return x + self.mlp(self.n2(x))


class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(256, DIM), nn.Embedding(CTX, DIM)
        self.bloecke = nn.Sequential(*[Block() for _ in range(SCHICHTEN)])
        self.norm, self.kopf = nn.LayerNorm(DIM), nn.Linear(DIM, 256)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, i):
        x = self.tok(i) + self.pos(torch.arange(i.shape[1]))
        return self.kopf(self.norm(self.bloecke(x)))


def format_frage(f):
    return f"\x00F: {f}\nA: "


def trainiere(model, daten, schritte, lr, name, sekunden=None):
    d = torch.tensor(list(daten), dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    beginn, s, fertig = time.time(), 0, False
    while not fertig:  # nach Schritten oder, falls angegeben, nach Zeit
        s += 1
        start = torch.randint(0, len(d) - CTX - 1, (BATCH,))
        x = torch.stack([d[i:i + CTX] for i in start])
        y = torch.stack([d[i + 1:i + CTX + 1] for i in start])
        loss = F.cross_entropy(model(x).view(-1, 256), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        fertig = time.time() - beginn >= sekunden if sekunden else s >= schritte
        if s % 100 == 0 or fertig:
            print(f"{name}: Schritt {s}, Loss {loss.item():.3f}", flush=True)
            torch.save(model.state_dict(), DATEI)


def antworte(model, frage, temperatur=0.3, roh=False):
    ids = list((frage if roh else format_frage(frage)).encode())
    neu = []
    with torch.no_grad():
        while len(neu) < 200:
            logits = model(torch.tensor([ids[-CTX:]]))[0, -1]
            werte, idx = torch.topk(logits, 5)
            n = idx[torch.multinomial(F.softmax(werte / temperatur, -1), 1)].item()
            if n == ENDE:
                break
            ids.append(n)
            neu.append(n)
    return bytes(neu).decode("utf-8", errors="replace").strip()


if __name__ == "__main__":
    modus = sys.argv[1] if len(sys.argv) > 1 else "chat"
    model = MiniGPT()
    if modus == "train":
        torch.manual_seed(1)
        print(f"{sum(p.numel() for p in model.parameters()):,} Parameter")
        minuten = float(os.environ.get("MINUTEN") or 0)  # 0 = feste Schrittzahl
        mit_korpus = os.path.exists("korpus.txt")
        mit_chat = os.path.exists("daten.jsonl")  # ohne diese Datei: nur Wikipedia
        korpus_s = minuten * 60 * (0.8 if mit_chat else 1) if mit_korpus else 0
        if mit_korpus:  # erst Sprache lernen
            with open("korpus.txt", "rb") as f:
                trainiere(model, f.read(20_000_000), SCHRITTE_KORPUS, 1e-3, "Korpus", korpus_s)
        if mit_chat:
            with open("daten.jsonl", encoding="utf-8") as f:
                paare = [[m["content"] for m in json.loads(z)["messages"]] for z in f if z.strip()]
            random.seed(1)
            text = []
            for _ in range(50):
                random.shuffle(paare)
                text += [format_frage(a) + b for a, b in paare]
            trainiere(model, "".join(text).encode(), SCHRITTE_CHAT, 1e-3, "Chat", minuten * 60 - korpus_s)
    else:
        if not os.path.exists(DATEI):
            sys.exit("Erst trainieren: python vonnull.py train")
        model.load_state_dict(torch.load(DATEI, weights_only=True))
        model.eval()
        while True:
            try:
                frage = input("\nDu: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if frage == "ende":
                break
            if frage:
                if modus == "weiter":  # Satzanfang fortsetzen
                    print(frage, antworte(model, frage + " ", 0.5, roh=True))
                else:
                    print("Mini:", antworte(model, frage))
