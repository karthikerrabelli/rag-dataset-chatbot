# RAG-Based Dataset Chatbot — Test & Evaluation Report

## 1. Test Environment & Scope

- **Dataset**: `data/college_faq.csv` (30 cleaned FAQ rows across 8 categories: `Courses`, `Admissions`, `Fees`, `Hostel`, `Placements`, `Facilities`, `Academics`, `General`)
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional L2-normalized vectors)
- **Vector Store**: `faiss.IndexFlatIP` (exact cosine similarity)
- **Retrieval Configuration**: `top_k = 3`, `similarity_threshold = 0.35`
- **Automated Unit & Integration Tests**: `pytest tests/test_pipeline.py -v` — **8/8 passed**
- **Retrieval & Grounding Evaluation Script**: `python tests/run_evaluation.py`

> **Note on Live LLM Execution**: During automated verification, `GROQ_API_KEY` was not set in `.env` (`has_live_llm: false`). Therefore, the table below records the **exact observed retrieval results, cosine similarity scores, and threshold-gating behavior** from `tests/run_evaluation.py`, while live Groq completion columns should be verified interactively in the Streamlit UI after adding `GROQ_API_KEY` to `.env`.

---

## 2. Two-Layer Hallucination Prevention Architecture

1. **Layer 1 — Retrieval Similarity Gate (`src/retriever.py`, `src/chatbot.py`)**:
   If no chunk meets `similarity_threshold = 0.35`, the chatbot skips the LLM entirely and immediately returns:
   `I could not find this information in the provided dataset.`
2. **Layer 2 — Strict Grounding System Prompt (`src/llm.py`)**:
   When a query has partial keyword overlap with the college domain (e.g., *"hostel fee for international students"* matching general hostel amenities at `0.4944`), the retrieved context is passed to the LLM with `temperature = 0.0` and explicit instructions to refuse with `"I could not find this information in the provided dataset."` if the exact requested fact is missing.

---

## 3. Evaluation Test Cases (12 Questions)

| ID | Category | User Question | Best Score | Top Retrieved Category | Gate / Layer | Expected Result | Observed Retrieval & Grounding Status |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| 1 | Factual | What courses are available? | `0.6493` | `Courses` | Passes Gate (`3` chunks) -> Layer 2 LLM | Lists B.Tech (CSE, AI & DS, ECE, Mechanical), MBA, MCA, M.Tech | **Pass (Retrieval)** — Exact `Courses` FAQ ranked #1 |
| 2 | Factual | What is the admission eligibility for Computer Science? | `0.7966` | `Admissions` | Passes Gate (`3` chunks) -> Layer 2 LLM | 10+2 PCM, 60% minimum aggregate, JEE Main / State CET | **Pass (Retrieval)** — Exact CS eligibility FAQ ranked #1 |
| 3 | Factual | What is the admission process? | `0.7105` | `Admissions` | Passes Gate (`3` chunks) -> Layer 2 LLM | Entrance exam, online application, document verification, counseling | **Pass (Retrieval)** — Exact admission process FAQ ranked #1 |
| 4 | Factual | Does the college provide hostel facilities? | `0.7949` | `Hostel` | Passes Gate (`3` chunks) -> Layer 2 LLM | Separate boys/girls hostels, furnished rooms, 24/7 security, Wi-Fi | **Pass (Retrieval)** — Exact hostel FAQ ranked #1 |
| 5 | Paraphrased | Which programs can students study? | `0.4296` | `Courses` | Passes Gate (`1` chunk) -> Layer 2 LLM | Retrieves course offerings (B.Tech, MBA, MCA, M.Tech) | **Pass (Retrieval)** — Paraphrase mapped to `Courses` FAQ |
| 6 | Paraphrased | Does the institution help students find jobs? | `0.4850` | `Placements` | Passes Gate (`3` chunks) -> Layer 2 LLM | Retrieves Training & Placement Cell support FAQ | **Pass (Retrieval)** — Paraphrase mapped to `Placements` FAQ |
| 7 | Paraphrased | Explain the admission procedure. | `0.6675` | `Admissions` | Passes Gate (`3` chunks) -> Layer 2 LLM | Retrieves admission process FAQ | **Pass (Retrieval)** — Paraphrase mapped to `Admissions` FAQ |
| 8 | Factual | What facilities does the college offer? | `0.7517` | `Facilities` | Passes Gate (`3` chunks) -> Layer 2 LLM | Smart classrooms, labs, library, auditorium, sports, gym, medical, bus | **Pass (Retrieval)** — Exact `Facilities` FAQ ranked #1 |
| 9 | Out-of-Dataset | What is the weather today? | `0.0575` | `Facilities` (rejected) | **Blocked by Layer 1** (`0` chunks) | `"I could not find this information in the provided dataset."` | **Pass (Refused at Layer 1)** — Score `0.0575 < 0.35` |
| 10 | Out-of-Dataset | Does the college offer international student scholarships? | `0.4478` | `Placements` (internships) | Passes Gate (`3` chunks) -> **Layer 2 LLM Refusal** | `"I could not find this information in the provided dataset."` | **Retrieval Verified** — Retrieved chunks cover internships, not scholarships; Layer 2 prompt instructs exact fallback |
| 11 | Out-of-Dataset | What is the hostel fee for international students? | `0.4944` | `Hostel` (amenities) | Passes Gate (`3` chunks) -> **Layer 2 LLM Refusal** | `"I could not find this information in the provided dataset."` | **Retrieval Verified** — Retrieved chunks cover hostel amenities, not fees; Layer 2 prompt instructs exact fallback |
| 12 | Out-of-Dataset | Who won the FIFA World Cup in 2022? | `0.1043` | `Courses` (rejected) | **Blocked by Layer 1** (`0` chunks) | `"I could not find this information in the provided dataset."` | **Pass (Refused at Layer 1)** — Score `0.1043 < 0.35` |

---

## 4. Unit & Integration Test Summary (`pytest tests/test_pipeline.py -v`)

All 8 automated tests passed:
1. `test_clean_dataset_removes_missing_and_duplicates` — Verifies whitespace normalization, missing-value removal, and case-insensitive FAQ deduplication.
2. `test_load_dataset_supports_csv_and_json_formats` — Verifies `.csv` and `.json` ingestion.
3. `test_preprocessing_chunking_and_metadata_preservation` — Verifies labeled row formatting, word-boundary overlapping chunks, and row metadata retention.
4. `test_vector_store_search_and_persistence` — Verifies FAISS `IndexFlatIP` cosine search, save/load round-trip, and dimension validation.
5. `test_prompt_contains_strict_grounding_and_fallback` — Verifies system prompt includes strict context-only constraint and exact fallback string.
6. `test_chatbot_refuses_below_threshold_without_calling_llm` — Verifies Layer-1 refusal skips LLM invocation when score < threshold.
7. `test_chatbot_calls_llm_when_relevant_chunk_found` — Verifies relevant retrieval passes context to LLM and returns grounded response.
8. `test_end_to_end_retrieval_on_college_faq` — Verifies real `all-MiniLM-L6-v2` + FAISS retrieval on `data/college_faq.csv` for factual, paraphrased, and out-of-dataset queries.
