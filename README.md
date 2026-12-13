# RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers user questions **strictly from a supplied CSV or JSON dataset**. When an answer is not available in the dataset, the chatbot refuses to guess and responds with:

> `I could not find this information in the provided dataset.`

---

## Architecture

```text
User Question
   │
   ▼
Sentence Transformer Embedding (all-MiniLM-L6-v2)
   │
   ▼
FAISS Vector Index (Cosine Similarity, Top-K)
   │
   ├── Best Score < Similarity Threshold ──► Refusal Fallback
   │
   ▼
Retrieved Context + Strict Grounding Prompt ──► LLM (Groq / Ollama / Hugging Face)
   │
   ▼
Grounded Answer + Source Citations ──► Streamlit Chat UI
```

---

## Features

- **Dataset Ingestion & Cleaning (`src/data_loader.py`)**: Loads `.csv` or `.json` files, normalizes whitespace, drops missing rows, and deduplicates records.
- **Document Preparation & Chunking (`src/preprocessing.py`)**: Converts each dataset row into labeled text (`Category | Question | Answer`) and splits overly long records into overlapping chunks while preserving row metadata.
- **Semantic Embeddings (`src/embeddings.py`)**: Generates L2-normalized `all-MiniLM-L6-v2` embeddings using `sentence-transformers`.
- **FAISS Vector Store (`src/vector_store.py`)**: Indexes document vectors using `faiss.IndexFlatIP` for cosine similarity search with save/load support.
- **Top-K Retrieval & Threshold Gating (`src/retriever.py`)**: Retrieves top-$k$ chunks and rejects weak matches below a configurable cosine similarity threshold.
- **Two-Layer Hallucination Prevention (`src/llm.py`, `src/chatbot.py`)**:
  1. **Retrieval Gate**: Rejects irrelevant queries before invoking the LLM.
  2. **Strict Prompting**: Instructs the LLM to rely exclusively on the retrieved dataset records and return the fallback refusal if the answer is absent.
- **Interactive Streamlit UI (`app.py`)**:
  - Conversation history & clear-chat button
  - Expandable retrieved source rows & cosine similarity scores
  - Custom CSV/JSON dataset upload (bonus)
  - Multi-provider LLM selection: **Groq** (default), **Ollama**, and **Hugging Face** (bonus)
  - Dataset & Retrieval Inspector tab (bonus)

---

## Technology Stack

| Component | Technology |
| :--- | :--- |
| Language | Python 3.10+ (verified on Python 3.14) |
| Data Processing | Pandas, NumPy |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | FAISS (`faiss-cpu`) |
| LLM Provider | Groq API (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `openai/gpt-oss-20b`), plus optional Ollama & Hugging Face |
| Interface | Streamlit |
| Testing | Pytest |

---

## Project Structure

```text
chartbord_Rag/
├── data/
│   └── college_faq.csv         # 30-row College FAQ dataset
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # CSV/JSON loading & cleaning
│   ├── preprocessing.py        # Text formatting & chunking
│   ├── embeddings.py           # Sentence Transformer wrapper
│   ├── vector_store.py         # FAISS IndexFlatIP store
│   ├── retriever.py            # Top-K & similarity threshold retriever
│   ├── llm.py                  # Strict grounded LLM client (Groq/Ollama/HF)
│   └── chatbot.py              # End-to-end RAG orchestrator
├── tests/
│   ├── test_pipeline.py        # Unit & integration tests
│   └── run_evaluation.py       # 12-question retrieval & grounding evaluator
├── app.py                      # Streamlit web interface
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes .env, .venv, caches
├── README.md                   # Project documentation
└── test_report.md              # Evaluation results across 12 test cases
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your Groq API key (never commit `.env` to GitHub):

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant
```

> You can obtain a free Groq API key at [https://console.groq.com/keys](https://console.groq.com/keys). Alternatively, you can paste the key into the Streamlit sidebar for the current session only.

---

## Running the Application

Start the Streamlit app from the project root:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`).

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Select the repository (`karthikerrabelli/rag-dataset-chatbot`), branch `main`, and main file path `app.py`.
4. Under **Advanced settings -> Secrets**, add your server-side key in TOML format:
   ```toml
   GROQ_API_KEY = "your_actual_groq_api_key"
   GROQ_MODEL = "llama-3.1-8b-instant"
   ```
   (If omitted, users can still enter their own Groq or Hugging Face API key in the sidebar.)
5. Click **Deploy**.

---

## Running Tests & Evaluation

Run unit tests:
```bash
pytest tests/test_pipeline.py -v
```

Run the 12-question evaluation script (runs retrieval diagnostics, and also runs live Groq generation when `GROQ_API_KEY` is set):
```bash
python tests/run_evaluation.py
```

---

## Sample Questions & Expected Behavior

| Type | Question | Expected Behavior |
| :--- | :--- | :--- |
| Factual | *What courses are available?* | Lists B.Tech (CSE, AI & DS, ECE, Mechanical), MBA, MCA, and M.Tech. |
| Factual | *What is the admission eligibility for Computer Science?* | States 10+2 PCM with 60% minimum aggregate and valid JEE Main / State Engineering Entrance score. |
| Paraphrased | *Does the institution help students find jobs?* | Retrieves the placement support FAQ and summarizes Training & Placement Cell support. |
| Out-of-Dataset | *What is the weather today?* | Refuses with `"I could not find this information in the provided dataset."` |
| Out-of-Dataset | *What is the hostel fee for international students?* | Refuses with `"I could not find this information in the provided dataset."` |


expected output

![output](image.png)