# Document Processing Service Manual

## Upload limits
The service accepts PDF, Markdown, and plain-text files up to 50 MB each. A single batch may contain at most 200 files. Unsupported formats are rejected with an error that identifies the file name and accepted extensions.

## Extraction behavior
PDFs are processed one page at a time. Layout-aware text extraction attempts to preserve spacing in tables, but scanned pages without a text layer produce no useful text and require OCR before ingestion. Charts and complex merged cells are not reconstructed as structured data.

## Operations and troubleshooting
The indexing worker retries transient storage errors three times with exponential backoff. Invalid documents are sent to the quarantine queue and do not block valid files in the same batch. Operators can replay a quarantined document after correcting its source file.
