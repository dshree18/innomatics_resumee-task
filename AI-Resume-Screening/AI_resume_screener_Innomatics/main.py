"""
main.py
-------
AI Resume Screening System — Main Pipeline Runner
Internship Assignment: GenAI — AI Resume Screening System with Tracing
Organization: Innomatics Technology Hub

Pipeline Flow:
  Resume → Skill Extraction → Matching → Scoring → Explanation → LangSmith Tracing

Features:
  ✅ Groq LLM (llama3-8b-8192) — fast & free
  ✅ LangChain LCEL modular chains
  ✅ LangSmith tracing with tags per candidate
  ✅ Few-shot prompting
  ✅ Structured JSON output
  ✅ 3 candidates: Strong / Average / Weak
"""

import os
import json
from dotenv import load_dotenv
from langsmith import traceable

# Load environment variables from .env
load_dotenv()

# ── Validate required env vars ────────────────────────────────────────────────
required_vars = ["GROQ_API_KEY", "LANGCHAIN_API_KEY"]
for var in required_vars:
    if not os.getenv(var):
        raise EnvironmentError(
            f"\n❌ Missing environment variable: {var}\n"
            f"   Please set it in your .env file.\n"
            f"   See .env file for instructions."
        )

# ── Import chains ─────────────────────────────────────────────────────────────
from chains.pipeline import (
    get_llm,
    build_skill_extraction_chain,
    build_matching_chain,
    build_scoring_chain,
    build_explanation_chain,
)


# ─────────────────────────────────────────────
# Helper: Load text files
# ─────────────────────────────────────────────

def load_file(path: str) -> str:
    """Load a text file and return its content."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ─────────────────────────────────────────────
# Core Pipeline — traced with LangSmith
# ─────────────────────────────────────────────

@traceable(
    name="resume_screening_pipeline",
    tags=["resume-screening", "data-scientist"]
)
def run_screening_pipeline(
    candidate_name: str,
    candidate_type: str,
    resume_text: str,
    job_description: str,
    llm
) -> dict:
    """
    Full screening pipeline for one candidate.
    Decorated with @traceable → auto-traced in LangSmith.

    Args:
        candidate_name  : Name of the candidate
        candidate_type  : "Strong" / "Average" / "Weak"
        resume_text     : Raw resume text
        job_description : Job description text
        llm             : Groq LLM instance

    Returns:
        Full screening result as a dictionary
    """

    print(f"\n{'='*60}")
    print(f"  Processing: {candidate_name} [{candidate_type} Candidate]")
    print(f"{'='*60}")

    # ── Build all chains ──────────────────────────────────────────
    skill_chain      = build_skill_extraction_chain(llm)
    matching_chain   = build_matching_chain(llm)
    scoring_chain    = build_scoring_chain(llm)
    explanation_chain = build_explanation_chain(llm)

    # ── STEP 1: Skill Extraction ──────────────────────────────────
    print("\n🔍 Step 1: Extracting skills...")
    extracted_profile = skill_chain.invoke({"resume": resume_text})
    print(f"   ✅ Extracted: {json.dumps(extracted_profile, indent=2)}")

    # ── STEP 2: Matching ──────────────────────────────────────────
    print("\n🔗 Step 2: Matching with job description...")
    matching_result = matching_chain.invoke({
        "job_description": job_description,
        "extracted_profile": json.dumps(extracted_profile)
    })
    print(f"   ✅ Matched: {json.dumps(matching_result, indent=2)}")

    # ── STEP 3: Scoring ───────────────────────────────────────────
    print("\n📊 Step 3: Scoring candidate...")
    score_result = scoring_chain.invoke({
        "job_description": job_description,
        "extracted_profile": json.dumps(extracted_profile),
        "matching_result": json.dumps(matching_result)
    })
    print(f"   ✅ Score: {json.dumps(score_result, indent=2)}")

    # ── STEP 4: Explanation ───────────────────────────────────────
    print("\n💡 Step 4: Generating explanation...")
    explanation = explanation_chain.invoke({
        "extracted_profile": json.dumps(extracted_profile),
        "matching_result": json.dumps(matching_result),
        "score_result": json.dumps(score_result),
        "job_description": job_description
    })
    print(f"   ✅ Explanation: {json.dumps(explanation, indent=2)}")

    # ── Compile final result ──────────────────────────────────────
    result = {
        "candidate_name":    candidate_name,
        "candidate_type":    candidate_type,
        "extracted_profile": extracted_profile,
        "matching_result":   matching_result,
        "score_result":      score_result,
        "explanation":       explanation,
    }

    return result


# ─────────────────────────────────────────────
# Pretty Print Final Summary
# ─────────────────────────────────────────────

def print_final_summary(results: list[dict]):
    """Print a clean summary table of all candidates."""

    print("\n\n" + "="*70)
    print("              📋  FINAL SCREENING SUMMARY REPORT")
    print("="*70)
    print(f"{'Candidate':<20} {'Type':<10} {'Score':<8} {'Grade':<12} {'Recommendation'}")
    print("-"*70)

    for r in results:
        name  = r["candidate_name"]
        ctype = r["candidate_type"]
        score = r["score_result"].get("score", "N/A")
        grade = r["score_result"].get("grade", "N/A")
        rec   = r["explanation"].get("recommendation", "N/A")
        print(f"{name:<20} {ctype:<10} {str(score):<8} {grade:<12} {rec}")

    print("="*70)
    print("\n📌 Detailed Explanations:")
    print("-"*70)
    for r in results:
        print(f"\n👤 {r['candidate_name']} ({r['candidate_type']})")
        exp = r["explanation"]
        print(f"   Summary    : {exp.get('summary', 'N/A')}")
        print(f"   Strengths  : {exp.get('strengths', 'N/A')}")
        print(f"   Weaknesses : {exp.get('weaknesses', 'N/A')}")

    print("\n✅ All runs traced in LangSmith.")
    print(f"   👉 View at: https://smith.langchain.com")
    print(f"   👉 Project : {os.getenv('LANGCHAIN_PROJECT', 'ai-resume-screener')}")


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────

def main():
    print("\n🚀 AI Resume Screening System")
    print("   Powered by: Groq (LLaMA3) + LangChain + LangSmith")
    print("   Role: Data Scientist\n")

    # ── Load job description ──────────────────────────────────────
    job_description = load_file("resumes/job_description.txt")

    # ── Define candidates ─────────────────────────────────────────
    candidates = [
        {
            "name": "Priya Sharma",
            "type": "Strong",
            "resume_file": "resumes/strong_candidate.txt"
        },
        {
            "name": "Rahul Verma",
            "type": "Average",
            "resume_file": "resumes/average_candidate.txt"
        },
        {
            "name": "Amit Gupta",
            "type": "Weak",
            "resume_file": "resumes/weak_candidate.txt"
        },
    ]

    # ── Initialize LLM once (reused across all candidates) ───────
    llm = get_llm()

    # ── Run pipeline for each candidate ──────────────────────────
    all_results = []

    for candidate in candidates:
        resume_text = load_file(candidate["resume_file"])
        result = run_screening_pipeline(
            candidate_name=candidate["name"],
            candidate_type=candidate["type"],
            resume_text=resume_text,
            job_description=job_description,
            llm=llm
        )
        all_results.append(result)

    # ── Print final summary ───────────────────────────────────────
    print_final_summary(all_results)

    # ── Save results to JSON file ─────────────────────────────────
    output_path = "screening_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n💾 Results saved to: {output_path}")


if __name__ == "__main__":
    main()
