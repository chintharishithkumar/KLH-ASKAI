# KLH AskAI — Technical Note
**GENesis AI 1.0 | Problem 1: Academic Rules Assistant**

**Objective.** Provide natural-language answers about the supplied Y25 KLH academic regulations using document-grounded retrieval-augmented generation. The only knowledge source is KLH_Document.pdf. No model training or prewritten answers are used.

**Document ingestion and chunking.** PyMuPDF extracts native page text and table cells. Image-based tables are extracted using grid-aware Tesseract OCR. The grading table contents are visually verified against the official PDF to correct OCR confusion between letters, numbers and Greek mathematical symbols. Section headings and page boundaries organize passages; long passages use approximately 230 words with 40 words of overlap. Compact tables are kept intact. Every chunk has a unique ID, section title, printed page number and physical PDF page index. The source file hash is checked before use.

**Retrieval.** BM25 locates exact policy terms and numeric conditions. Nomic embeddings from Ollama provide semantic retrieval; vectors are cached locally and compared with cosine similarity. Weighted reciprocal rank fusion balances lexical and semantic rankings. For multi-part questions, several clause-level query views are combined; adjacent sections of the same rule can also be retrieved. The top ten passages are passed automatically to the LLM. If semantic embeddings are unavailable, BM25 still retrieves dynamically.

**Prompt and generation.** A pretrained Ollama chat model receives the question, the retrieved passages, and a system prompt limiting factual claims to supplied evidence. It must preserve numeric requirements, exceptions, conditions and approval requirements; use structured claim-to-source IDs; and return “not_found” when no evidence supports an answer, or “partial” for incomplete coverage.

**Citation validation and interface.** The backend rejects unknown source IDs and resolves each accepted citation from indexed metadata. The portal displays answer claims, section/page citations, source passages, and links to exact PDF pages. Citation ID validation is not a proof of factual entailment; source inspection is essential. All inference runs locally after model downloads.

**Evaluation.** Tests check expected retrieval pages for all ten given questions and unseen queries, citation ID rejection, document serving, and API behavior. The evaluate.py script runs the real model against required and out-of-scope questions for final manual factual review. This prototype avoids answer templates and separates tests from runtime knowledge.
