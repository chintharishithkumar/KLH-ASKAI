import io
import json
import os
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

import rag
from app import app, index

ROOT=Path(__file__).resolve().parent


class RetrievalTests(unittest.TestCase):
    def test_all_required_pages(self):
        queries=json.loads((ROOT/"queries.json").read_text(encoding="utf-8"))
        for i,q in enumerate(queries,1):
            if "pages" not in q:
                continue
            with self.subTest(query=i):
                results,mode,_=index.retrieve(q["question"],semantic=False)
                self.assertTrue(set(q["pages"]).issubset({r["printed_page"] for r in results}))
                # All printed pages must resolve to their actual PDF location.
                self.assertTrue(all(r["printed_page"]==r["pdf_page"]+1 for r in results))

    def test_ocr_table_is_preserved(self):
        absolute=[c for c in index.chunks if c["section"]=="(i) Absolute Grading" and "OCR table" in c["text"]]
        self.assertTrue(absolute)
        self.assertIn("Very Good | A | 8 | 70 - 79",absolute[0]["text"])
        self.assertIn("Outstanding | O | 10",absolute[0]["text"])
        self.assertEqual(absolute[0]["printed_page"],16)

    def test_table_formatting_keeps_row_cells_together(self):
        # Grading table: 70 - 79 must appear on the exact same numbered row as A and 8.
        absolute=[c for c in index.chunks if c["id"]=="C057"]
        formatted=rag._format_evidence(absolute)
        self.assertIn("Row 3 -> Performance: Very Good; Letter Grade: A; Grade Point: 8; Percentage of marks: 70 - 79",formatted)
        # Evaluation split table: sub-headers (A+B) and B must merge cleanly with pass percent.
        eval_chunk=[c for c in index.chunks if c["id"]=="C046"]
        formatted_eval=rag._format_evidence(eval_chunk)
        self.assertIn("College / School Name: College of Engineering",formatted_eval)
        self.assertIn("Minimum requirement for pass percent (A+B): 40",formatted_eval)
        self.assertIn("Minimum requirement for pass percent B: 40",formatted_eval)

    def test_reject_invented_citation(self):
        result=rag.validate({"status":"answered","items":[{"claim":"Unsupported","source_ids":["C99999"]}]},index.chunks[:2])
        self.assertEqual(result,("needs_review",[],[]))

    def test_not_found(self):
        self.assertEqual(rag.validate({"status":"not_found","items":[]},index.chunks[:2]),("not_found",[],[]))


class GroqProviderTests(unittest.TestCase):
    def test_groq_schema_has_no_strict_forbidden_keywords(self):
        raw_schema=json.dumps(rag.GROQ_SCHEMA)
        self.assertNotIn("minItems",raw_schema)
        self.assertNotIn("maxItems",raw_schema)

    def test_groq_request_payload_and_response(self):
        captured={}
        fake_response={
            "model":"openai/gpt-oss-20b",
            "choices":[{"message":{"content":json.dumps({
                "status":"answered",
                "items":[{"claim":"72% corresponds to grade A with grade point 8.","source_ids":["C057"]}]
            })}}],
            "usage":{"prompt_tokens":450,"completion_tokens":60,"completion_tokens_details":{"reasoning_tokens":18}},
        }
        class FakeResp:
            def read(self):
                return json.dumps(fake_response).encode("utf-8")
            def __enter__(self):
                return self
            def __exit__(self,*args):
                return False
        def fake_urlopen(req,timeout=None):
            captured["url"]=req.full_url
            captured["auth"]=req.get_header("Authorization")
            captured["body"]=json.loads(req.data.decode("utf-8"))
            return FakeResp()

        c57=[c for c in index.chunks if c["id"]=="C057"]
        with patch.dict(os.environ,{"GROQ_API_KEY":"test-secret-key-do-not-leak"}),patch("urllib.request.urlopen",side_effect=fake_urlopen):
            parsed=rag.generate_groq("What grade does 72% get?",c57)
        self.assertEqual(parsed["status"],"answered")
        self.assertEqual(captured["url"],rag.GROQ_API_URL)
        self.assertEqual(captured["auth"],"Bearer test-secret-key-do-not-leak")
        self.assertEqual(captured["body"]["model"],"openai/gpt-oss-20b")
        self.assertEqual(captured["body"]["reasoning_effort"],"low")
        self.assertEqual(captured["body"]["response_format"]["type"],"json_schema")
        self.assertTrue(captured["body"]["response_format"]["json_schema"]["strict"])
        self.assertEqual(rag._gen_local.metrics["reasoning_tokens"],18)

    def test_groq_missing_key(self):
        with patch.dict(os.environ,{"GROQ_API_KEY":""}):
            with self.assertRaises(rag.ProviderError) as ctx:
                rag.generate_groq("Test?",index.chunks[:1])
        self.assertEqual(ctx.exception.status_code,503)

    def test_groq_rate_limit_429(self):
        err=urllib.error.HTTPError(
            rag.GROQ_API_URL,429,"Too Many Requests",
            {"Retry-After":"5"},io.BytesIO(b'{"error":{"message":"rate limit"}}')
        )
        with patch.dict(os.environ,{"GROQ_API_KEY":"test-secret-key"}),patch("urllib.request.urlopen",side_effect=err):
            with self.assertRaises(rag.ProviderError) as ctx:
                rag.generate_groq("Test?",index.chunks[:1])
        self.assertEqual(ctx.exception.status_code,429)
        self.assertNotIn("test-secret-key",str(ctx.exception))


class APITests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
    def test_home_and_pdf(self):
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertIn("KLH AskAI",self.client.get("/").text)
        self.assertEqual(self.client.get("/document").headers["content-type"],"application/pdf")
    def test_health_never_exposes_groq_key(self):
        secret="gsk_super_secret_should_never_appear"
        with patch.dict(os.environ,{"GROQ_API_KEY":secret}):
            res=self.client.get("/api/health")
        self.assertEqual(res.status_code,200)
        self.assertTrue(res.json()["groq_configured"])
        self.assertNotIn(secret,res.text)
    def test_validation(self):
        self.assertEqual(self.client.post("/api/ask",json={"question":""}).status_code,422)
        self.assertEqual(self.client.post("/api/ask",json={"question":"Valid?","provider":"invalid"}).status_code,422)
    def test_mocked_model_response_pipeline(self):
        # Simulated model, only to test API wiring, never used by the real application.
        q="What is the minimum attendance needed for course promotion?"
        def fake_generate(question,chunks,provider=None):
            c=chunks[0]
            return {"status":"answered","items":[{"claim":"Integration test response","source_ids":[c["id"]]}]}
        with patch.object(rag,"SEMANTIC",False),patch.object(rag,"generate",side_effect=fake_generate):
            res=self.client.post("/api/ask",json={"question":q,"provider":"ollama"})
        self.assertEqual(res.status_code,200)
        data=res.json()
        self.assertEqual(data["status"],"answered")
        self.assertEqual(data["provider"],"ollama")
        self.assertIn("retrieval_ms",data)
        self.assertIn("generation_ms",data)
        self.assertIn(data["items"][0]["source_ids"][0],[x["id"] for x in data["sources"]])
    def test_healthz_endpoint(self):
        res=self.client.get("/healthz")
        self.assertEqual(res.status_code,200)
        body=res.json()
        self.assertEqual(body["status"],"ok")
        self.assertIn("retrieval_mode",body)
        self.assertIn("groq_configured",body)
    def test_rate_limit_protection(self):
        import app as app_mod
        with app_mod._rate_lock:
            app_mod._rate_buckets.clear()
        with patch.object(app_mod,"RATE_LIMIT_PER_MIN",2),patch.object(rag,"SEMANTIC",False),patch.object(rag,"generate",return_value={"status":"not_found","items":[]}):
            r1=self.client.post("/api/ask",json={"question":"Test one?","provider":"groq"})
            r2=self.client.post("/api/ask",json={"question":"Test two?","provider":"groq"})
            r3=self.client.post("/api/ask",json={"question":"Test three?","provider":"groq"})
        self.assertEqual(r1.status_code,200)
        self.assertEqual(r2.status_code,200)
        self.assertEqual(r3.status_code,429)
        self.assertIn("Retry-After",r3.headers)
        with app_mod._rate_lock:
            app_mod._rate_buckets.clear()
    def test_cloud_disables_ollama_provider(self):
        with patch.object(rag,"OLLAMA_ENABLED",False):
            with self.assertRaises(rag.ProviderError) as ctx:
                rag.resolve_provider("ollama")
        self.assertEqual(ctx.exception.status_code,503)
    def test_model_unavailable(self):
        with patch.object(rag,"SEMANTIC",False),patch.object(rag,"generate",side_effect=rag.OllamaError("Model unavailable")):
            res=self.client.post("/api/ask",json={"question":"What is attendance?","provider":"ollama"})
        self.assertEqual(res.status_code,503)


if __name__=="__main__":
    unittest.main()
