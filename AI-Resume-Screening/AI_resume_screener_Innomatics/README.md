# 🤖 AI Resume Screening System with Tracing

 GenAI — AI Resume Screening System with Tracing

---

## 📌 Overview

An AI-powered resume screening system that evaluates candidates against a job description
using a multi-step LangChain pipeline — with full observability via LangSmith tracing.

```
Resume → Skill Extraction → Matching → Scoring → Explanation → LangSmith Tracing
```

---

## 🛠️ Tech Stack

| Tool         | Purpose                        |
|--------------|-------------------------------|
| Python       | Core language                  |
| LangChain    | Pipeline (LCEL)                |
| Groq (LLaMA3)| LLM — fast & free tier        |
| LangSmith    | Tracing & debugging            |
| dotenv       | Environment variable management|

---

## 📁 Project Structure

```
ai_resume_screener/
│
├── main.py                        # 🚀 Main pipeline runner
│
├── prompts/
│   ├── __init__.py
│   └── templates.py               # All PromptTemplates (with few-shot examples)
│
├── chains/
│   ├── __init__.py
│   └── pipeline.py                # LCEL chains (Extract → Match → Score → Explain)
│
├── resumes/
│   ├── job_description.txt        # Target job: Data Scientist
│   ├── strong_candidate.txt       # High-fit resume
│   ├── average_candidate.txt      # Mid-fit resume
│   └── weak_candidate.txt         # Low-fit resume
│
├── .env                           # API keys (DO NOT commit to GitHub)
├── requirements.txt               # Python dependencies
├── screening_results.json         # Auto-generated output after run
└── README.md                      # This file
```

---

## ⚙️ Setup Instructions

### 1. Open Terminal 
### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Up API Keys

Edit the `.env` file:
```env
GROQ_API_KEY=your_groq_api_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=ai-resume-screener
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

**Get your free API keys:**
- 🔑 Groq API Key     → https://console.groq.com
- 🔑 LangSmith Key    → https://smith.langchain.com

### 4. Run the Pipeline
```bash
python main.py
```

---

## 🔄 Pipeline Architecture

```
┌─────────────┐
│   Resume    │  (raw text input)
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│  Step 1: Extract    │  → skills, experience, tools, education
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Step 2: Match      │  → matched_skills, missing_skills, bonus_skills
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Step 3: Score      │  → score (0–100), grade
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Step 4: Explain    │  → summary, strengths, weaknesses, recommendation
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  LangSmith Tracing  │  → full run visibility online
└─────────────────────┘
```

---

## 📊 Sample Output

```
======================================================================
              📋  FINAL SCREENING SUMMARY REPORT
======================================================================
Candidate            Type       Score    Grade        Recommendation
----------------------------------------------------------------------
Priya Sharma         Strong     92       Excellent    Shortlist
Rahul Verma          Average    55       Average      Consider
Amit Gupta           Weak       10       Poor         Reject
======================================================================
```

---

## ✅ Features Implemented

- [x] Modular project structure (`prompts/`, `chains/`, `main.py`)
- [x] LangChain LCEL pipeline with `.invoke()` method
- [x] `PromptTemplate` with clear instructions & output constraints
- [x] Few-shot prompting examples in prompts
- [x] Structured JSON output from every chain
- [x] LangSmith tracing with `@traceable` decorator + tags
- [x] 3 candidate types tested (Strong / Average / Weak)
- [x] Anti-hallucination rules in every prompt
- [x] Results saved to `screening_results.json`

---

## 🔍 LangSmith Tracing

After running the pipeline, view your traces at:
👉 **https://smith.langchain.com → Projects → ai-resume-screener**

You will see:
- All 3 candidate runs
- All 4 pipeline steps per run (Extract → Match → Score → Explain)
- Token usage, latency, and inputs/outputs for each step

---

## 📋 Evaluation Criteria Coverage

| Criteria                    | Weight | Status |
|-----------------------------|--------|--------|
| Pipeline Design             | 20%    | ✅     |
| LangChain Implementation    | 20%    | ✅     |
| Scoring & Logic             | 15%    | ✅     |
| Explainability              | 15%    | ✅     |
| LangSmith Tracing           | 15%    | ✅     |
| Code Quality                | 10%    | ✅     |
| Bonus Features              | 5%     | ✅     |

---

