from rag import Index, ollama, MODEL, EMBED_MODEL
print("Checking Ollama models...")
print("Installed:", [m["name"] for m in ollama("/api/tags").get("models", [])])
print("Creating semantic index with", EMBED_MODEL)
idx=Index()
idx.prepare()
print("Index ready:", len(idx.chunks), "chunks. Chat model:",MODEL)
