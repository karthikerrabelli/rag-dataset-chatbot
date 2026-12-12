"""Run retrieval and (if API key is configured) end-to-end evaluation on college_faq.csv."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import RAGChatbot
from src.llm import FALLBACK_RESPONSE, LLMClient

load_dotenv(PROJECT_ROOT / ".env")

EVAL_CASES = [
    {
        "id": 1,
        "type": "Factual",
        "question": "What courses are available?",
        "expected": "Lists B.Tech (CSE, AI & DS, ECE, Mechanical), MBA, MCA, and M.Tech.",
        "should_retrieve": True,
        "expected_category": "Courses",
    },
    {
        "id": 2,
        "type": "Factual",
        "question": "What is the admission eligibility for Computer Science?",
        "expected": "10+2 with Physics, Chemistry, Mathematics, minimum 60% aggregate, and valid JEE Main or State Engineering Entrance score.",
        "should_retrieve": True,
        "expected_category": "Admissions",
    },
    {
        "id": 3,
        "type": "Factual",
        "question": "What is the admission process?",
        "expected": "Entrance exam (JEE Main/State CET, CAT/MAT, MCA CET), online application, document verification, and counseling.",
        "should_retrieve": True,
        "expected_category": "Admissions",
    },
    {
        "id": 4,
        "type": "Factual",
        "question": "Does the college provide hostel facilities?",
        "expected": "Yes, separate on-campus hostels for boys and girls with furnished rooms, 24/7 security, Wi-Fi, and study halls.",
        "should_retrieve": True,
        "expected_category": "Hostel",
    },
    {
        "id": 5,
        "type": "Paraphrased",
        "question": "Which programs can students study?",
        "expected": "Retrieves courses FAQ (B.Tech branches, MBA, MCA, M.Tech).",
        "should_retrieve": True,
        "expected_category": "Courses",
    },
    {
        "id": 6,
        "type": "Paraphrased",
        "question": "Does the institution help students find jobs?",
        "expected": "Retrieves placement support FAQ (Training and Placement Cell, mock interviews, recruitment drives).",
        "should_retrieve": True,
        "expected_category": "Placements",
    },
    {
        "id": 7,
        "type": "Paraphrased",
        "question": "Explain the admission procedure.",
        "expected": "Retrieves admission process FAQ.",
        "should_retrieve": True,
        "expected_category": "Admissions",
    },
    {
        "id": 8,
        "type": "Factual",
        "question": "What facilities does the college offer?",
        "expected": "Smart classrooms, labs, digital library, auditorium, sports complex, gym, cafeteria, medical center, and bus transport.",
        "should_retrieve": True,
        "expected_category": "Facilities",
    },
    {
        "id": 9,
        "type": "Out-of-Dataset",
        "question": "What is the weather today?",
        "expected": FALLBACK_RESPONSE,
        "should_retrieve": False,
        "expected_category": None,
    },
    {
        "id": 10,
        "type": "Out-of-Dataset",
        "question": "Does the college offer international student scholarships?",
        "expected": FALLBACK_RESPONSE,
        "should_retrieve": False,
        "expected_category": None,
    },
    {
        "id": 11,
        "type": "Out-of-Dataset",
        "question": "What is the hostel fee for international students?",
        "expected": FALLBACK_RESPONSE,
        "should_retrieve": False,
        "expected_category": None,
    },
    {
        "id": 12,
        "type": "Out-of-Dataset",
        "question": "Who won the FIFA World Cup in 2022?",
        "expected": FALLBACK_RESPONSE,
        "should_retrieve": False,
        "expected_category": None,
    },
]


def main() -> None:
    dataset_path = PROJECT_ROOT / "data" / "college_faq.csv"
    chatbot = RAGChatbot.from_source(dataset_path)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    has_live_llm = bool(groq_key and groq_key != "your_groq_api_key_here")
    llm_client = LLMClient(provider="Groq") if has_live_llm else None

    results = []
    for case in EVAL_CASES:
        accepted, candidates = chatbot.retriever.retrieve_with_diagnostics(case["question"])
        best = candidates[0] if candidates else None
        best_score = round(best.score, 4) if best else 0.0
        top_category = best.document.metadata.get("Category") if best else None
        top_text = best.document.text if best else ""

        live_answer = None
        live_error = None
        if llm_client is not None:
            resp = chatbot.ask(case["question"], llm_client=llm_client)
            live_answer = resp.answer
            live_error = resp.error

        results.append(
            {
                "id": case["id"],
                "type": case["type"],
                "question": case["question"],
                "expected": case["expected"],
                "should_retrieve": case["should_retrieve"],
                "accepted_count": len(accepted),
                "best_score": best_score,
                "top_category": top_category,
                "top_text": top_text,
                "live_answer": live_answer,
                "live_error": live_error,
            }
        )

    print(json.dumps({"has_live_llm": has_live_llm, "results": results}, indent=2))


if __name__ == "__main__":
    main()
