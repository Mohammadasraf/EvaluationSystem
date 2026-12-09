# ⚡ Universal Enterprise Candidate Evaluation System

An advanced, enterprise-grade AI-powered recruitment screening platform (`v18.3-Universal-Semantic-Extraction-Hybrid-PII-Security`) combining a **Deterministic Career Math Engine**, **Dual-Layer PII Anonymization**, **Multilingual Translation**, and **Chunked LLM Evaluation (Groq API)** to screen candidate resumes against job descriptions and custom evaluation rules.

---

## 🚀 Key Features

- **Universal Multilingual Semantic Extraction**: Automatically detects the language of incoming resumes and job descriptions, translates non-English documents into standardized English, and extracts structured full-time roles, internships, and education intervals.
- **Deterministic Career Math Engine**: Merges overlapping employment intervals, calculates exact full-time and internship durations (in inclusive months/years), and flags employment or education-to-job transition gaps ($\ge 2$ months) without relying on LLM arithmetic.
- **Dual-Layer Hybrid PII Protection**:
  - **Layer 1 (Pre-Translation)**: Locally masks emails, phone numbers, URLs/social profiles, and government IDs (SSN, PAN, Aadhaar, UK NI, Passport) before external API calls.
  - **Layer 2 (Post-Translation)**: Redacts street addresses, postal codes, candidate names, and demographic attributes (DOB, age, gender, marital status, nationality) prior to scoring and database logging.
- **Dynamic N-Rules Builder & Compliance Guardrails**: Create, edit, and delete custom rules on the fly, evaluated in batches with automated guardrail overrides for experience shortfalls and career stability gaps.
- **Multi-Format Ingestion & OCR Support**: Extracts text from PDFs, DOCX (paragraphs and tables), TXT files, and raster images (`PNG`, `JPG`, `JPEG`) using PyMuPDF and optional Tesseract OCR fallback.
- **Groq API Integration**: High-speed deterministic inference (`temperature=0.0`) powered by `openai/gpt-oss-20b` with `json_repair` resilience.
- **In-Memory Word (`.docx`) Reporting & SQLite Audit Trail**: Generates downloadable executive evaluation reports and logs anonymized evaluation snapshots into `candidate_evaluator.db`.

---

## 🛠️ Tech Stack

- **Frontend / UI**: [Streamlit](https://streamlit.io/) (5-Step Sequentially Gated Wizard)
- **AI Provider & JSON Parsing**: Groq API (`openai/gpt-oss-20b`), `json-repair`
- **Database**: SQLite3 (`candidate_evaluator.db`)
- **Document & Image Processing**: PyMuPDF (`fitz`), `python-docx`, `Pillow`, `pytesseract` (optional OCR)
- **Data Processing**: Pandas

---

## 📦 Prerequisites & Installation

1. **Install Python Dependencies**:
   ```bash
   pip install streamlit pymupdf python-docx pandas pillow groq json-repair pytesseract
   ```
   *(Note: Ensure the `pymupdf` package is installed to import `fitz`. For scanned PDFs and image resumes, also install the system [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) binary.)*

2. **Configure Groq API Key**:
   - Either enter your Groq API Key directly in the application sidebar at runtime, or add it to `.streamlit/secrets.toml`:
     ```toml
     GROQ_API_KEY = "your_groq_api_key_here"
     ```

3. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

---

## 🧭 5-Step Evaluation Workflow

1. **Step 1 — Job Description**: Upload a JD (`PDF`, `DOCX`, `TXT`) or paste raw text.
2. **Step 2 — Candidate CV**: Enter the candidate's name (hashed before storage) and upload or paste their resume (`PDF`, `DOCX`, `TXT`, `PNG`, `JPG`).
3. **Step 3 — Evaluation Rules**: Use the 5 built-in rules or add/edit custom criteria.
4. **Step 4 — Run & Results**: Execute the hybrid evaluation pipeline, review match scores, career gap breakdowns, and recruiter action items, and download the `.docx` report.
5. **Step 5 — Audit Trail**: Inspect historical anonymized evaluation records stored in `candidate_evaluator.db`.

> **Deployment Note**: By default, `candidate_evaluator.db` is stored on the local filesystem. On cloud hosts with ephemeral storage (such as Streamlit Community Cloud), local files reset when the container restarts or sleeps. For persistent cross-day storage in cloud deployments, mount a persistent volume or migrate persistence to an external database (e.g., PostgreSQL).