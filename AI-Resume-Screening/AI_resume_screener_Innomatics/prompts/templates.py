"""
prompts/templates.py
--------------------
All LangChain PromptTemplates used in the Resume Screening pipeline.
Includes few-shot examples for better accuracy and JSON-structured output.
"""


from langchain_core.prompts import PromptTemplate


# ─────────────────────────────────────────────
# STEP 1 — Skill Extraction Prompt
# ─────────────────────────────────────────────

SKILL_EXTRACTION_TEMPLATE = """
You are an expert HR analyst. Extract structured information from the resume below.

IMPORTANT RULES:
- Only extract skills, tools, and experience that are EXPLICITLY mentioned in the resume.
- Do NOT assume or infer any skills that are not clearly written.
- If a field has no data, write "Not mentioned".

--- FEW-SHOT EXAMPLES ---

Example Resume Snippet:
"Skilled in Python, SQL. Built a churn model using XGBoost. 1 year experience at ABC Corp."

Example Output:
{{
  "skills": ["Python", "SQL", "XGBoost"],
  "experience_years": "1 year",
  "tools": ["XGBoost"],
  "education": "Not mentioned",
  "domain_experience": ["Churn Prediction"]
}}

---

Now extract from this resume:

RESUME:
{resume}

Respond ONLY with a valid JSON object. No explanation, no markdown, no extra text.
"""

# ─────────────────────────────────────────────
# STEP 2 — Matching Logic Prompt
# ─────────────────────────────────────────────

MATCHING_TEMPLATE = """
You are a technical recruiter. Compare the candidate's extracted profile with the job requirements.

JOB DESCRIPTION:
{job_description}

CANDIDATE PROFILE (extracted):
{extracted_profile}

IMPORTANT RULES:
- Only match skills that are EXPLICITLY present in the candidate profile.
- Do NOT assume the candidate knows something if it is not listed.
- Be fair and objective.

Identify:
1. matched_skills — skills from the JD that the candidate HAS
2. missing_skills — skills from the JD that the candidate is MISSING
3. bonus_skills — extra skills the candidate has beyond the JD

Respond ONLY with a valid JSON object like this:
{{
  "matched_skills": [...],
  "missing_skills": [...],
  "bonus_skills": [...]
}}

No explanation, no markdown, no extra text.
"""

# ─────────────────────────────────────────────
# STEP 3 — Scoring Prompt
# ─────────────────────────────────────────────

SCORING_TEMPLATE = """
You are a hiring manager. Assign a fit score from 0 to 100 for this candidate.

JOB DESCRIPTION:
{job_description}

CANDIDATE PROFILE:
{extracted_profile}

MATCHING RESULT:
{matching_result}

SCORING GUIDE:
- 80–100: Excellent fit. Meets almost all requirements + bonus skills.
- 60–79:  Good fit. Meets most requirements with minor gaps.
- 40–59:  Average fit. Meets some requirements but significant gaps.
- 20–39:  Weak fit. Meets very few requirements.
- 0–19:   Poor fit. Not suitable for this role.

IMPORTANT RULES:
- Base the score ONLY on information present in the candidate profile.
- Do NOT inflate or deflate the score based on assumptions.

Respond ONLY with a valid JSON object like this:
{{
  "score": <integer between 0 and 100>,
  "grade": "<Excellent / Good / Average / Weak / Poor>"
}}

No explanation, no markdown, no extra text.
"""

# ─────────────────────────────────────────────
# STEP 4 — Explanation Prompt
# ─────────────────────────────────────────────

EXPLANATION_TEMPLATE = """
You are an AI recruitment assistant. Write a clear, professional explanation for why
this candidate received their score for the Data Scientist role.

CANDIDATE PROFILE:
{extracted_profile}

MATCHING RESULT:
{matching_result}

SCORE RESULT:
{score_result}

JOB DESCRIPTION:
{job_description}

IMPORTANT RULES:
- Be specific. Mention actual skills from the profile.
- Do NOT make up skills or experience not present in the profile.
- Keep it professional and concise (3–5 sentences).

Respond ONLY with a valid JSON object like this:
{{
  "summary": "<2-sentence overall summary>",
  "strengths": "<what the candidate does well>",
  "weaknesses": "<what the candidate is missing>",
  "recommendation": "<Shortlist / Consider / Reject>"
}}

No explanation, no markdown, no extra text.
"""


# ─────────────────────────────────────────────
# Build PromptTemplate objects
# ─────────────────────────────────────────────

skill_extraction_prompt = PromptTemplate(
    input_variables=["resume"],
    template=SKILL_EXTRACTION_TEMPLATE
)

matching_prompt = PromptTemplate(
    input_variables=["job_description", "extracted_profile"],
    template=MATCHING_TEMPLATE
)

scoring_prompt = PromptTemplate(
    input_variables=["job_description", "extracted_profile", "matching_result"],
    template=SCORING_TEMPLATE
)

explanation_prompt = PromptTemplate(
    input_variables=["extracted_profile", "matching_result", "score_result", "job_description"],
    template=EXPLANATION_TEMPLATE
)
