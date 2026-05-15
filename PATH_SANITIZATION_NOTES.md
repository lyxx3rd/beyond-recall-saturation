# Path Sanitization Notes

This package replaces private local paths and service endpoints with release
placeholders such as `LOCAL_RAG_SERVICE`, `RESTRICTED_DATA_PATH`, and documented
environment variables. Some relative historical experiment paths are retained in
scripts and reports to preserve provenance and to show where generated artifacts
were written in the original run layout.

Public script convention:

```bash
BASE_MODEL="${BASE_MODEL:-${QWEN3_RERANKER_0P6B_PATH}}"
RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"
```

Recommended public report convention:

```json
{
  "reranker_model": "Qwen_Reranker_Stage2_v1",
  "settings": {
    "rag_url": "local retrieval service, set with RAG_URL"
  }
}
```

The original `config.json` with private paths is not included. A sanitized
`config.example.json` is provided instead. Current result JSONs use model names
or placeholders instead of private experiment paths.
