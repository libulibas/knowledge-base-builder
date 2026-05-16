import os, sys
from anthropic import Anthropic
from dotenv import load_dotenv
load_dotenv()
MODEL = "claude-sonnet-4-20250514"

def claude(prompt, system="", max_tokens=2000, tools=None, messages=None):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("Set ANTHROPIC_API_KEY (copy .env.example to .env).")
    c = Anthropic(api_key=key)
    kw = dict(model=MODEL, max_tokens=max_tokens,
              messages=messages or [{"role": "user", "content": prompt}])
    if system: kw["system"] = system
    if tools: kw["tools"] = tools
    r = c.messages.create(**kw)
    if tools: return r
    return "".join(b.text for b in r.content if b.type == "text")



import re, uuid, requests, chromadb

class KnowledgeBase:
    def __init__(self, path="./chroma_db"):
        self.db = chromadb.PersistentClient(path=path)
        self.col = self.db.get_or_create_collection(
            "kb", metadata={"hnsw:space": "cosine"})

    def _chunk(self, t, n=800, ov=100):
        w = t.split(); out = []
        i = 0
        while i < len(w):
            out.append(" ".join(w[i:i+n])); i += n - ov
        return out or [t]

    def add_text(self, text, source="doc"):
        ch = self._chunk(text)
        self.col.add(ids=[f"{source}-{uuid.uuid4().hex[:6]}-{i}"
                          for i in range(len(ch))],
                     documents=ch,
                     metadatas=[{"source": source}] * len(ch))
        return len(ch)

    def add_url(self, url):
        html = requests.get(url, timeout=20).text
        return self.add_text(re.sub(r"\s+", " ",
                             re.sub(r"<[^>]+>", " ", html)), source=url)

    def add_file(self, path):
        return self.add_text(open(path, encoding="utf-8",
                                  errors="ignore").read(), source=path)

    def ask(self, q, k=4):
        ctx = self.col.query(query_texts=[q], n_results=k)["documents"][0]
        return claude(f"Answer using ONLY this context, else say you don't "
                      f"know.\n\nContext:\n{chr(10).join(ctx)}\n\nQ: {q}")

if __name__ == "__main__":
    kb = KnowledgeBase()
    kb.add_text("Claude is an AI model by Anthropic. RAG grounds answers in "
                "retrieved context.", "seed")
    print(kb.ask("Who makes Claude?"))
