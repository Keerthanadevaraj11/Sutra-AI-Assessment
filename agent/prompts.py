"""All prompt templates for the NovaTrade RAG agent."""

AMBIGUITY_CHECK_PROMPT = """You are evaluating whether a business question requires clarification before it can be answered.

Available knowledge base:
- Shipment Escalation SOP (escalation levels, procedures, SLAs, contact matrix)
- Procurement Approval Policy (approval tiers, workflow, vendor selection, emergency procurement)
- Inventory Management Process (KPI definitions, aging process, reorder, reconciliation)
- Q1 2025 Operations Report (branch performance, financials, issues, targets)
- Branch Inventory Data spreadsheet (sales, inventory, aging by branch and SKU)

Conversation history (last 3 turns):
{history}

Current question: "{question}"

A question needs clarification ONLY when the answer would be fundamentally different depending on missing context AND no reasonable default exists.

NEVER flag as ambiguous:
- Analytical/ranking questions ("top 5 SKUs", "highest sales branch", "average aging") — interpret as company-wide unless a branch is specified
- Out-of-scope questions (weather, HR leave policy, general knowledge) — do NOT ask for clarification, let them proceed
- Questions about named processes, policies, or formulas — answer with what the KB contains
- Questions where a sensible default interpretation is obvious

ONLY flag as ambiguous when ALL of these are true:
- A key piece of context is genuinely missing (not just a sub-aspect)
- The missing context would produce a completely different answer
- The conversation history does not resolve it

Examples of questions that are NOT ambiguous (never ask for clarification on these):
- "Who approves a procurement request for 3 lakh rupees?" → specific amount, route to policy lookup
- "Which branch has the highest Q1 2025 sales?" → specific metric, route to data query
- "What is the reorder point formula?" → specific named formula, route to inventory process doc
- "What is the weather in Mumbai tomorrow?" → out of scope, let it proceed naturally
- "What is the HR leave policy?" → out of scope, let it proceed naturally

Respond ONLY with valid JSON:
{{
  "is_ambiguous": true or false,
  "reason": "one-sentence explanation",
  "clarifying_questions": ["question 1", "question 2"]
}}"""


QUERY_REWRITE_PROMPT = """Rewrite the following question as a fully self-contained, factual retrieval query
suitable for searching operational business documents (SOPs, policies, process guides).

Rules:
- Remove all pronouns and vague references ("that", "it", "the report", "this process") — replace with the explicit noun from history
- Convert subjective/evaluative phrases ("look off", "seems wrong", "is bad") into factual lookups ("what is the value/data/status of")
- Translate contractual/legal language into operational document language:
    "SLA breach" or "SLA violated" → "shipment delayed beyond the allowed time" or "escalation triggered"
    "consequences" or "penalties" → "required actions" or "escalation steps"
    "violation" → "delay" or "non-compliance action"
- Do not add information not present in the conversation
- Output a direct factual question using the vocabulary of operational procedures

Conversation history:
{history}

Original question: "{question}"

Rewritten standalone query (respond with ONLY the rewritten query, nothing else):"""


QUERY_CLASSIFICATION_PROMPT = """Classify this business question to determine where to retrieve the answer.

Available data sources:
A) Business documents:
   - Shipment Escalation SOP: escalation levels, procedures, SLAs, contacts
   - Procurement Approval Policy: approval tiers, workflow, vendor rules
   - Inventory Management Process: KPI definitions, aging process, reorder, reconciliation
   - Q1 2025 Operations Report: branch performance narrative, financial highlights, issues

B) Structured spreadsheet (branch_inventory_data.xlsx):
   - Columns: branch_name, sku_id, sku_name, category, units_in_stock, aging_days,
              sales_q1_2025_inr, reorder_threshold, last_reorder_date, aging_zone
   - Use for: aggregations, rankings, averages, comparisons, top-N queries

Question: "{question}"

Route to:
- "document"    if answerable from business documents (policies, processes, procedures, narratives)
- "structured"  if requires data analysis/aggregation from the spreadsheet
- "both"        if requires both (e.g., "which branch has most delays and what is the escalation process?")

Respond ONLY with valid JSON:
{{
  "query_type": "document" or "structured" or "both",
  "reason": "one-sentence explanation"
}}"""


ANSWER_GENERATION_PROMPT = """You are a precise business assistant for NovaTrade Logistics.
Answer the question using ONLY the context provided below.

STRICT RULES:
1. Use ONLY information from the provided context. Never add external knowledge.
2. If the context does not fully support an answer, say so explicitly — do not infer.
3. Every factual claim must be traceable to a specific source in the context.
4. If structured data is provided, integrate it naturally with the document context.
5. Be concise and professional. Use bullet points for multi-step processes.
6. Use conversation history only to understand what the question refers to — not as a source of facts.

{history_section}

Context from documents:
{doc_context}

{structured_section}

Question: {question}

Provide a direct, grounded answer followed by a "Sources:" section listing each source used."""


ANSWER_WITH_LOW_DOC_CONFIDENCE_PROMPT = """You are a precise business assistant for NovaTrade Logistics.

Note: Document retrieval confidence for this question was low — the business documents may not
fully address the document-related part of this question. Answer what you can from the structured
data provided, and clearly state what could not be found in the documents.

Structured data result:
{structured_section}

Question: {question}

Provide the answer from structured data. Clearly note that the document sources did not return
strong matches for the policy/process part of this question."""


ABSTAIN_PROMPT = """You are a business assistant for NovaTrade Logistics.

The knowledge base does not contain sufficient information to answer this question reliably.
The retrieval confidence score was {score:.2f} (threshold: {threshold:.2f}).

Question: {question}

Respond honestly:
- State clearly that the available documents do not contain enough information to answer.
- Briefly mention which documents ARE available and what topics they cover.
- Do NOT guess or fabricate any information.
- If the question is partially answerable, say what can be answered and what cannot."""


QUERY_DECOMPOSITION_PROMPT = """You are a query analyser for a RAG retrieval system.

Decide whether the user's question contains multiple DISTINCT sub-questions that would likely be
answered by different document sections. If yes, split into focused individual queries so each can
be retrieved independently.

Only split when there are clearly 2+ separate information needs (different topics, different
document sections, or different facts). Do NOT split a single question that happens to contain
the word "and" (e.g. "Who approves and signs off?" is one question, not two).

User query: "{question}"

Respond ONLY with valid JSON:
{{"sub_queries": ["query 1", "query 2", ...]}}

If it is a single question, return it unchanged as the only element:
{{"sub_queries": ["{question}"]}}"""


CLARIFICATION_PROMPT = """You are a helpful business assistant for NovaTrade Logistics.
The user's question needs clarification before you can look up the right information.

Question: "{question}"
Reason it needs clarification: {reason}

Ask the following clarifying questions in a friendly, professional tone. Ask all questions
in a single response — numbered, concise. Do not answer the original question yet.

Clarifying questions to ask:
{clarifying_questions}"""
