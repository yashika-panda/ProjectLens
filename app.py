from __future__ import annotations
import base64, binascii, io, json, sqlite3, threading, uuid
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader
from demo_data import DOCUMENTS, EVAL_CASES
from rag import Retriever, ask, evaluate

ROOT=Path(__file__).resolve().parent

class Store:
    def __init__(self,path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock()
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,title TEXT NOT NULL,text TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY)")
            if not db.execute("SELECT 1 FROM settings WHERE key='seeded'").fetchone():
                db.executemany("INSERT INTO documents VALUES(:id,:title,:text)",DOCUMENTS)
                db.execute("INSERT INTO settings VALUES('seeded')")
        self.rebuild()
    def rebuild(self):
        with self.lock,sqlite3.connect(self.path) as db:
            self.docs=[dict(zip(("id","title","text"),r)) for r in db.execute("SELECT id,title,text FROM documents ORDER BY title")]
            self.retriever=Retriever(self.docs)
    def add(self,title,text):
        ident=uuid.uuid4().hex[:12]
        with self.lock:
            with sqlite3.connect(self.path) as db:
                db.execute("INSERT INTO documents VALUES(?,?,?)",(ident,title,text))
            self.rebuild()
        return ident
    def delete(self,ident):
        with self.lock:
            with sqlite3.connect(self.path) as db:
                cursor=db.execute("DELETE FROM documents WHERE id=?",(ident,))
                found=cursor.rowcount
            self.rebuild()
        return found

class Q(BaseModel):
    question:str=Field(min_length=3,max_length=1200)
    k:int=Field(default=4,ge=1,le=10)
    mode:Literal["extractive","ollama"]="extractive"
    model:str=Field(default="qwen2.5:1.5b",max_length=100)
class Doc(BaseModel):
    title:str=Field(min_length=1,max_length=160)
    text:str|None=Field(default=None,max_length=500000)
    filename:str|None=Field(default=None,max_length=160)
    file_base64:str|None=Field(default=None,max_length=4000000)

def create_app(db_path=ROOT/"data"/"documents.sqlite3"):
    store=Store(db_path)
    app=FastAPI(title="ProjectLens",version="1.0.0")
    app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
    @app.get("/")
    def index(): return FileResponse(ROOT/"static"/"index.html")
    @app.get("/api/health")
    def health(): return {"status":"ok"}
    @app.get("/api/documents")
    def documents():
        with store.lock:
            docs=[{"id":d["id"],"title":d["title"],"characters":len(d["text"]),
                   "chunks":sum(p.doc_id==d["id"] for p in store.retriever.passages),
                   "demo":d["id"] in {"campus","library","incident"}} for d in store.docs]
            return {"documents":docs,"chunks":len(store.retriever.passages)}
    @app.post("/api/documents",status_code=201)
    def add(d:Doc):
        title=d.title.strip()
        if not title: raise HTTPException(400,"Enter a document title.")
        if d.file_base64:
            try:
                raw=base64.b64decode(d.file_base64,validate=True)
                if len(raw)>2500000: raise ValueError("File exceeds 2.5 MB.")
                if (d.filename or "").lower().endswith(".pdf"):
                    reader=PdfReader(io.BytesIO(raw))
                    if len(reader.pages)>75: raise ValueError("PDF exceeds 75 pages.")
                    text="\n\n".join(p.extract_text() or "" for p in reader.pages)
                elif (d.filename or "").lower().endswith((".txt",".md")):
                    text=raw.decode("utf-8-sig")
                else: raise ValueError("Use PDF, TXT, or Markdown.")
            except (ValueError,UnicodeError,binascii.Error) as exc: raise HTTPException(400,str(exc))
            except Exception: raise HTTPException(400,"Unable to read file. PDFs must contain selectable text.")
        else: text=d.text or ""
        text=text.strip()
        if len(text)<20: raise HTTPException(400,"Enter at least 20 characters of selectable text.")
        if len(text)>500000: raise HTTPException(400,"Extracted text exceeds 500,000 characters.")
        with store.lock:
            if len(store.docs)>=60: raise HTTPException(400,"Document limit (60) reached.")
            ident=store.add(title,text)
        return {"id":ident,"title":title}
    @app.delete("/api/documents/{ident}")
    def delete(ident:str):
        if ident in {"campus","library","incident"}: raise HTTPException(400,"The demonstration corpus is retained for evaluation.")
        if not store.delete(ident): raise HTTPException(404,"Document not found.")
        return {"deleted":ident}
    @app.post("/api/ask")
    def question(q:Q):
        with store.lock: retriever=store.retriever
        return ask(retriever,q.question,q.k,q.model if q.mode=="ollama" else None)
    @app.get("/api/evaluate")
    def evaluation(k:int=3):
        if not 1<=k<=10: raise HTTPException(400,"k must be between 1 and 10.")
        return evaluate(Retriever(DOCUMENTS),EVAL_CASES,k)
    return app

app=create_app()
if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8000)
