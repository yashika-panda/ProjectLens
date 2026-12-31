import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import create_app
from demo_data import DOCUMENTS,EVAL_CASES
from rag import Retriever,ask,chunks,evaluate

class APITests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/"test.sqlite"
        self.client=TestClient(create_app(self.path))
    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()
    def test_pages_and_health(self):
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertIn("ProjectLens",self.client.get("/").text)
        self.assertEqual(self.client.get("/api/health").json(),{"status":"ok"})
    def test_grounded_query(self):
        r=self.client.post("/api/ask",json={"question":"Which retrieval method does Library Discovery use?"}).json()
        self.assertIn("TF-IDF",r["answer"])
        self.assertEqual(r["sources"][0]["doc_id"],"library")
        self.assertEqual(r["mode"],"extractive")
    def test_abstention(self):
        r=self.client.post("/api/ask",json={"question":"Who won the FIFA World Cup in 1998?"}).json()
        self.assertEqual(r["mode"],"abstained")
        self.assertEqual(r["sources"],[])
    def test_ingest_persist_and_delete(self):
        r=self.client.post("/api/documents",json={"title":"Nebula Guide","text":"Nebula uses a violet endpoint called starbridge to verify service connectivity."})
        self.assertEqual(r.status_code,201)
        ident=r.json()["id"]
        reopened=TestClient(create_app(self.path))
        response=reopened.post("/api/ask",json={"question":"What endpoint verifies Nebula connectivity?"}).json()
        self.assertEqual(response["sources"][0]["doc_id"],ident)
        self.assertTrue("starbridge" in response["answer"])
        self.assertEqual(reopened.delete("/api/documents/"+ident).status_code,200)
        response=reopened.get("/api/documents").json()
        self.assertNotIn(ident,[d["id"] for d in response["documents"]])
        reopened.close()
    def test_file_ingestion(self):
        import base64
        r=self.client.post("/api/documents",json={"title":"Text import","filename":"notes.md","file_base64":base64.b64encode(b"Document describing vector normalization for a search engine.").decode()})
        self.assertEqual(r.status_code,201)
        self.assertEqual(self.client.post("/api/documents",json={"title":"Bad","filename":"bad.exe","file_base64":"YQ=="}).status_code,400)
    def test_pdf_ingestion(self):
        # Make a minimal PDF with extractable text using a valid content stream.
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
        from io import BytesIO
        import base64
        writer=PdfWriter(); page=writer.add_blank_page(width=300,height=300)
        font=DictionaryObject({NameObject("/Type"):NameObject("/Font"),NameObject("/Subtype"):NameObject("/Type1"),NameObject("/BaseFont"):NameObject("/Helvetica")})
        page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({NameObject("/F1"):writer._add_object(font)})})
        stream=DecodedStreamObject(); stream.set_data(b"BT /F1 12 Tf 20 150 Td (Quantum ledger uses a checksum for validation.) Tj ET")
        page[NameObject("/Contents")]=writer._add_object(stream); buf=BytesIO();writer.write(buf)
        r=self.client.post("/api/documents",json={"title":"PDF import","filename":"doc.pdf","file_base64":base64.b64encode(buf.getvalue()).decode()})
        self.assertEqual(r.status_code,201,r.text)
        q=self.client.post("/api/ask",json={"question":"What does Quantum ledger use for validation?"}).json()
        self.assertIn("checksum",q["answer"])
    def test_validation(self):
        self.assertEqual(self.client.post("/api/documents",json={"title":"Empty","text":"short"}).status_code,400)
        self.assertEqual(self.client.post("/api/ask",json={"question":"abc","k":99}).status_code,422)
        self.assertEqual(self.client.get("/api/evaluate?k=99").status_code,400)
        self.assertEqual(self.client.delete("/api/documents/campus").status_code,400)
    def test_benchmark(self):
        r=self.client.get("/api/evaluate?k=3").json()
        self.assertEqual(r["cases"],8);self.assertEqual(r["recall"],1.0)
        self.assertEqual(r["mrr"],1.0);self.assertEqual(r["abstention"],1.0)
    def test_ollama_and_fallback(self):
        with patch("rag.ollama_answer",return_value="The system uses TF-IDF. [1]"):
            r=self.client.post("/api/ask",json={"question":"Library Discovery retrieval baseline","mode":"ollama"}).json()
            self.assertEqual(r["mode"],"local LLM")
        with patch("rag.ollama_answer",side_effect=ConnectionError):
            r=self.client.post("/api/ask",json={"question":"Library Discovery retrieval baseline","mode":"ollama"}).json()
            self.assertEqual(r["mode"],"extractive");self.assertTrue(r["note"])
    def test_invalid_llm_citations(self):
        from rag import ollama_answer
        from io import BytesIO
        hits=Retriever(DOCUMENTS).search("Library Discovery")
        class MockResponse(BytesIO):
            pass
        fake=MockResponse(json.dumps({"message":{"content":"Invented reference [99]."}}).encode())
        with patch("urllib.request.urlopen",return_value=fake):
            with self.assertRaises(ValueError):ollama_answer("query",hits,"demo")
    def test_chunk_overlap(self):
        p=list(chunks(" ".join(map(str,range(300)))))
        self.assertTrue(set(p[0].split()) & set(p[1].split()))
        self.assertEqual(p[-1].split()[-1],"299")

if __name__=="__main__": unittest.main()
