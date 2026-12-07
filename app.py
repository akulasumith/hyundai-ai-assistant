import os, re, uuid, sqlite3, hashlib, secrets
from contextlib import closing
from datetime import datetime, timedelta, timezone
import jwt
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# load KEY=VALUE pairs from a local .env file (kept out of git) if present
_envp = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_envp):
    for _l in open(_envp, encoding="utf-8-sig"):
        _l = _l.strip()
        if _l and not _l.startswith("#") and "=" in _l:
            _k, _v = _l.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.getenv("DATA_DIR", os.path.join(BASE, "data"))
SECRET = os.getenv("SECRET_KEY", "dev-secret-change-me")
API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
os.makedirs(f"{DATA}/pdfs", exist_ok=True)
DB = f"{DATA}/app.db"

def db():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c

with closing(db()) as c:
    c.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE, pw TEXT);
    CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, user_id INT, name TEXT, model TEXT,
        path TEXT, uploaded_at TEXT, status TEXT, error TEXT);
    CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc_id INT, page INT, text TEXT);
    """)
    c.commit()

# ---------- auth ----------
def hash_pw(pw, salt=None):
    salt = salt or secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()
    return f"{salt}${h}"

def check_pw(pw, stored):
    salt, h = stored.split("$")
    return secrets.compare_digest(hash_pw(pw, salt).split("$")[1], h)

def make_token(uid):
    exp = datetime.now(timezone.utc) + timedelta(days=7)
    return jwt.encode({"sub": str(uid), "exp": exp}, SECRET, "HS256")

bearer = HTTPBearer(auto_error=False)
def user_id(cred: HTTPAuthorizationCredentials = Depends(bearer)):
    if not cred:
        raise HTTPException(401, "Not authenticated")
    try:
        return int(jwt.decode(cred.credentials, SECRET, ["HS256"])["sub"])
    except Exception:
        raise HTTPException(401, "Invalid or expired token")

class Cred(BaseModel):
    email: str
    password: str

app = FastAPI(title="Hyundai Automotive Assistant")

@app.post("/api/register")
def register(b: Cred):
    email = b.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(400, "Invalid email")
    if len(b.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")
    with closing(db()) as c:
        try:
            cur = c.execute("INSERT INTO users(email,pw) VALUES(?,?)", (email, hash_pw(b.password)))
            c.commit()
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Email already registered")
        return {"token": make_token(cur.lastrowid)}

@app.post("/api/login")
def login(b: Cred):
    with closing(db()) as c:
        u = c.execute("SELECT * FROM users WHERE email=?", (b.email.strip().lower(),)).fetchone()
    if not u or not check_pw(b.password, u["pw"]):
        raise HTTPException(401, "Wrong email or password")
    return {"token": make_token(u["id"])}

# ---------- documents ----------
def chunk(t, size=1000, overlap=200):
    out, i = [], 0
    while i < len(t):
        out.append(t[i:i + size])
        i += size - overlap
    return out

def process(doc_id):
    with closing(db()) as c:
        d = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        try:
            n = 0
            for p, page in enumerate(PdfReader(d["path"]).pages, 1):
                text = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()
                for ch in chunk(text):
                    c.execute("INSERT INTO chunks(doc_id,page,text) VALUES(?,?,?)", (doc_id, p, ch))
                    n += 1
            status, err = ("Processed", None) if n else ("Failed", "No extractable text (scanned PDF?)")
        except Exception as e:
            status, err = "Failed", str(e)[:200]
        c.execute("UPDATE documents SET status=?, error=? WHERE id=?", (status, err, doc_id))
        c.commit()

@app.get("/api/documents")
def list_docs(uid: int = Depends(user_id)):
    with closing(db()) as c:
        rows = c.execute("SELECT id,name,model,uploaded_at,status,error FROM documents "
                         "WHERE user_id=? ORDER BY id DESC", (uid,)).fetchall()
    return [dict(r) for r in rows]

@app.post("/api/documents")
def upload(bg: BackgroundTasks, model: str = Form(...), file: UploadFile = File(...), uid: int = Depends(user_id)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are allowed")
    path = f"{DATA}/pdfs/{uuid.uuid4().hex}.pdf"
    with open(path, "wb") as f:
        f.write(file.file.read())
    with closing(db()) as c:
        cur = c.execute("INSERT INTO documents(user_id,name,model,path,uploaded_at,status) VALUES(?,?,?,?,?,'Processing')",
                        (uid, file.filename, model.strip(), path, datetime.now().strftime("%Y-%m-%d %H:%M")))
        c.commit()
    bg.add_task(process, cur.lastrowid)
    return {"id": cur.lastrowid}

def own_doc(c, uid, doc_id):
    d = c.execute("SELECT * FROM documents WHERE id=? AND user_id=?", (doc_id, uid)).fetchone()
    if not d:
        raise HTTPException(404, "Not found")
    return d

@app.get("/api/documents/{doc_id}/file")
def view(doc_id: int, uid: int = Depends(user_id)):
    with closing(db()) as c:
        d = own_doc(c, uid, doc_id)
    return FileResponse(d["path"], media_type="application/pdf")

@app.delete("/api/documents/{doc_id}")
def delete(doc_id: int, uid: int = Depends(user_id)):
    with closing(db()) as c:
        d = own_doc(c, uid, doc_id)
        c.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        c.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        c.commit()
    try: os.remove(d["path"])
    except OSError: pass
    return {"ok": True}

# ---------- RAG ----------
MODELS = ["alcazar", "creta", "i20", "aura", "venue", "verna", "exter", "tucson", "i10", "nios", "ioniq", "santro"]
GENERIC = ["more reasons to pick hyundai", "a hyundai for every", "plot c-11", "terms & conditions apply", "t&c apply"]
COMPARE = re.compile(r"\b(compare|comparison|vs|versus|difference|better|recommend|suitable|features?)\b", re.I)
BOOST = "specifications engine power torque mileage transmission safety airbags comfort technology features dimensions"
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

def retrieve(uid, q, k=6):
    with closing(db()) as c:
        rows = c.execute("SELECT ch.id, ch.doc_id, ch.page, ch.text, d.name, d.model FROM chunks ch JOIN documents d ON d.id=ch.doc_id "
                         "WHERE d.user_id=? AND d.status='Processed'", (uid,)).fetchall()
    named = [m for m in MODELS if re.search(rf"\b{re.escape(m)}\b", q.lower())]
    missing = [m for m in named if not any(m in r["model"].lower() or m in r["name"].lower() for r in rows)]
    if not rows:
        return [], missing
    qx = q + " " + BOOST if (named or COMPARE.search(q)) else q
    qx = re.sub(r"\b(variant|trim)s\b", r"\1", qx, flags=re.I)   # brochures say "Variant"
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    X = vec.fit_transform([r["text"] for r in rows])
    sims = cosine_similarity(vec.transform([qx]), X).ravel()
    for i, r in enumerate(rows):          # demote generic marketing / legal boilerplate pages
        if any(g in r["text"].lower() for g in GENERIC):
            sims[i] *= 0.3
    order = sims.argsort()[::-1]
    picked = []
    for m in (named or [None]):
        hits = [i for i in order if sims[i] > 0.02 and
                (m is None or m in rows[i]["model"].lower() or m in rows[i]["name"].lower())]
        picked += hits[:k]
    seen, out = set(), []
    for i in picked:
        key = re.sub(r"\W+", "", rows[i]["text"].lower())[:200]   # drop duplicate chunks (repeated pages)
        if key in seen:
            continue
        seen.add(key)
        r = rows[i]
        out.append({"doc": r["name"], "model": r["model"], "page": r["page"], "text": r["text"]})
    if re.search(r"\b(variants?|trims?)\b", q, re.I):
        # variant grids need the whole page (header row + every feature row), not small fragments
        pages = {}
        for i in order[:60]:
            r = rows[i]
            if re.search(r"\bvariant\b", r["text"], re.I) and \
               (not named or any(m in r["model"].lower() or m in r["name"].lower() for m in named)):
                pages.setdefault((r["doc_id"], r["page"]), r)
            if len(pages) >= 4:
                break
        full = []
        for (d, pg), r in pages.items():
            txt = "\n".join(x["text"] for x in sorted((x for x in rows if x["doc_id"] == d and x["page"] == pg), key=lambda x: x["id"]))
            full.append({"doc": r["name"], "model": r["model"], "page": pg, "text": txt[:7000]})
        keys = {(f["doc"], f["page"]) for f in full}
        out = full + [o for o in out if (o["doc"], o["page"]) not in keys]
        out = out[:10]
    return out, missing

SYSTEM = """You are a Hyundai automotive consultant. Answer ONLY from the numbered brochure excerpts provided.
- Cite sources inline like [S1], [S2].
- For feature lists, group by category (Exterior, Interior, Comfort, Technology and connectivity, Safety and ADAS, Engine and performance) and include every feature the excerpts mention; do not stop after a few.
- For comparisons use a markdown table (rows = features, columns = vehicles/variants). Put "Not stated in brochure" where an excerpt lacks a value.
- For recommendations, state the customer's needs, then recommend with reasons tied to cited specs.
- If the excerpts do not support part of the answer, say so explicitly. NEVER invent specifications, prices or features."""

class ChatIn(BaseModel):
    question: str
    history: list[dict] = []

def call_llm(hist, user_text):
    if GEMINI_KEY:
        import json, urllib.request, urllib.error
        contents = [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]} for m in hist]
        contents.append({"role": "user", "parts": [{"text": user_text}]})
        body = json.dumps({"system_instruction": {"parts": [{"text": SYSTEM}]}, "contents": contents}).encode()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_KEY}"
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["candidates"][0]["content"]["parts"][0]["text"]
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="ignore")[:300].replace(GEMINI_KEY, "***")
            raise RuntimeError(f"Gemini {e.code}: {detail}")
    import anthropic
    r = anthropic.Anthropic().messages.create(model=LLM_MODEL, max_tokens=1500, system=SYSTEM,
                                              messages=hist + [{"role": "user", "content": user_text}])
    return r.content[0].text

@app.post("/api/chat")
def chat(b: ChatIn, uid: int = Depends(user_id)):
    broad = bool(re.search(r"\b(features?|list|all|variants?|everything)\b", b.question, re.I))
    ctx, missing = retrieve(uid, b.question, k=14 if broad else 6)
    note = f"No brochure has been uploaded for: {', '.join(m.title() for m in missing)}. " if missing else ""
    if not ctx:
        return {"answer": note + "The uploaded brochures don't contain information to answer this. "
                "Upload the relevant Hyundai brochure (and wait until it shows Processed).", "sources": []}
    context = "\n\n".join(f"[S{i+1}] ({s['doc']} | {s['model']} | page {s['page']})\n{s['text']}" for i, s in enumerate(ctx))
    sources = [{"id": f"S{i+1}", "doc": s["doc"], "page": s["page"], "snippet": s["text"][:300]} for i, s in enumerate(ctx)]
    if not (API_KEY or GEMINI_KEY):
        txt = (note + "_No AI key set, so I can only show matching brochure passages (add GEMINI_API_KEY or ANTHROPIC_API_KEY "
               "to get written answers and comparison tables):_\n\n" +
               "\n\n".join(f"**[S{i+1}] {s['doc']} p.{s['page']}**\n{s['text'][:500]}" for i, s in enumerate(ctx[:4])))
        return {"answer": txt, "sources": sources}
    hist = [m for m in b.history[-6:] if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
    while hist and hist[0]["role"] != "user":
        hist.pop(0)
    user_text = (f"Brochure excerpts:\n{context}\n\n" + (f"Note: {note}Tell the user this.\n\n" if note else "") +
                 f"Question: {b.question}")
    try:
        return {"answer": call_llm(hist, user_text), "sources": sources}
    except Exception as e:
        raise HTTPException(502, f"LLM error: {e}")

app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")

@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))
