"""
chains/pipeline.py
------------------
Defines all LangChain LCEL chains for the Resume Screening pipeline.

Pipeline Steps:
  1. skill_extraction_chain  — Extract skills/experience from resume
  2. matching_chain          — Match resume against job description
  3. scoring_chain           — Assign a 0-100 fit score
  4. explanation_chain       — Generate human-readable explanation

Each chain uses: PromptTemplate | LLM | StrOutputParser (LCEL pipe syntax)
"""

import json
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from prompts.templates import (
    skill_extraction_prompt,
    matching_prompt,
    scoring_prompt,
    explanation_prompt,
)


# ─────────────────────────────────────────────
# Initialize Groq LLM
# ─────────────────────────────────────────────

def get_llm():
    """
    Returns a ChatGroq LLM instance.
    Model: llama3-8b-8192 — fast, free tier on Groq.
    """
    return ChatGroq(
       model="llama-3.3-70b-versatile",
        temperature=0.1,       # Low temp = deterministic, factual outputs
        max_tokens=1024,
    )


# ─────────────────────────────────────────────
# JSON Cleaner Helper
# ─────────────────────────────────────────────

def clean_json_output(text: str) -> dict:
    """
    Strips markdown code fences and parses JSON safely.
    LLMs sometimes wrap JSON in ```json ... ``` — this handles that.
    """
    text = text.strip()
    # Remove markdown fences if present
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip().strip("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        # Return raw text in a dict if JSON parsing fails
        return {"raw_output": text, "parse_error": str(e)}


# ─────────────────────────────────────────────
# CHAIN 1 — Skill Extraction Chain
# ─────────────────────────────────────────────

def build_skill_extraction_chain(llm):
    """
    Chain: skill_extraction_prompt | LLM | StrOutputParser | JSON cleaner
    Input:  {"resume": <resume_text>}
    Output: dict with skills, experience, tools, education
    """
    chain = (
        skill_extraction_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(clean_json_output)
    )
    return chain


# ─────────────────────────────────────────────
# CHAIN 2 — Matching Chain
# ─────────────────────────────────────────────

def build_matching_chain(llm):
    """
    Chain: matching_prompt | LLM | StrOutputParser | JSON cleaner
    Input:  {"job_description": <jd_text>, "extracted_profile": <json_str>}
    Output: dict with matched_skills, missing_skills, bonus_skills
    """
    chain = (
        matching_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(clean_json_output)
    )
    return chain


# ─────────────────────────────────────────────
# CHAIN 3 — Scoring Chain
# ─────────────────────────────────────────────

def build_scoring_chain(llm):
    """
    Chain: scoring_prompt | LLM | StrOutputParser | JSON cleaner
    Input:  {"job_description", "extracted_profile", "matching_result"}
    Output: dict with score (int) and grade (str)
    """
    chain = (
        scoring_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(clean_json_output)
    )
    return chain


# ─────────────────────────────────────────────
# CHAIN 4 — Explanation Chain
# ─────────────────────────────────────────────

def build_explanation_chain(llm):
    """
    Chain: explanation_prompt | LLM | StrOutputParser | JSON cleaner
    Input:  {"extracted_profile", "matching_result", "score_result", "job_description"}
    Output: dict with summary, strengths, weaknesses, recommendation
    """
    chain = (
        explanation_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(clean_json_output)
    )
    return chain
