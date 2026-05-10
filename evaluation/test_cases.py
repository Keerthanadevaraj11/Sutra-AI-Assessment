"""
Ground-truth test cases for evaluating the NovaTrade RAG assistant.

Each test case defines:
  - question:          The user query
  - expected_sources:  Which document(s) should be retrieved
  - expected_keywords: Key terms that must appear in a correct answer
  - ground_truth:      Reference answer used by RAGAS context_precision metric
  - query_type:        "document" | "structured" | "both"
  - should_abstain:    True if the system should refuse (question out of scope)
"""

TEST_CASES = [
    # ── Part 1 — Document retrieval & grounded answers ────────────────────────

    {
        "id": "DOC-001",
        "question": "What is the escalation process for delayed shipments?",
        "expected_sources": ["shipment_escalation_sop.pdf"],
        "expected_keywords": ["Level 1", "Level 2", "Level 3", "escalation", "delay", "hours"],
        "ground_truth": (
            "The shipment escalation process has three levels. "
            "Level 1 (1–4 hours delay): Warehouse staff log the delay in TMS, notify the warehouse supervisor, "
            "attempt contact with the driver, and update the customer with a revised ETA. Resolution target is 2 hours. "
            "Level 2 (4–24 hours delay): Warehouse supervisor escalates to the Regional Operations Manager, sends formal "
            "customer notification using template CUST-NOTIF-002, logs an incident report in DMS, and explores alternative "
            "routing. Resolution target is 8 hours. "
            "Level 3 (24+ hours or critical shipment delayed 8+ hours): Regional Manager immediately notifies VP of Operations, "
            "activates the Emergency Logistics Protocol (ELP) within 1 hour, initiates compensation assessment per SLA-CUST-001, "
            "Customer Account Manager calls the client within 2 hours, and a post-incident report is mandatory within 48 hours."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-002",
        "question": "What is the approval workflow for procurement requests?",
        "expected_sources": ["procurement_approval_policy.docx"],
        "expected_keywords": ["PRF-01", "approval", "Tier", "workflow", "vendor", "quotation"],
        "ground_truth": (
            "The procurement approval workflow has 8 steps: "
            "Step 1 — Requestor submits PRF-01 via the procurement portal. "
            "Step 2 — Direct manager reviews and approves within 24 hours. "
            "Step 3 — Procurement team validates vendor credentials and quotations. "
            "Step 4 — Financial compliance check (mandatory above ₹1,00,000). "
            "Step 5 — Tier-appropriate approver approves or rejects. "
            "Step 6 — Finance team generates a Purchase Order within 1 business day. "
            "Step 7 — Goods or services received and verified against the PO by the requestor. "
            "Step 8 — Invoice processed and payment released within 30-day standard terms."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-003",
        "question": "Explain the inventory aging KPI.",
        "expected_sources": ["inventory_management_process.docx"],
        "expected_keywords": ["aging", "Green", "Amber", "Red", "days", "warehouse entry"],
        "ground_truth": (
            "Inventory Aging is a KPI defined as the number of calendar days an SKU has been held in the warehouse "
            "since its date of entry, without being dispatched or sold. "
            "Calculation: Current Date minus Date of Warehouse Entry. "
            "Items are classified into three zones: "
            "Green Zone (0–30 days) — healthy stock, no action required; "
            "Amber Zone (31–60 days) — monitor closely, explore inter-branch transfer or promotional pricing; "
            "Red Zone (61+ days) — critical status, mandatory escalation to Supply Chain Director with resolution "
            "options including inter-branch transfer, markdown (max 40% without VP approval), vendor return, or write-off."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-004",
        "question": "Who needs to approve a procurement request for ₹3,00,000?",
        "expected_sources": ["procurement_approval_policy.docx"],
        "expected_keywords": ["VP", "Tier 2", "₹50,001", "₹5,00,000", "2 vendor quotations"],
        "ground_truth": (
            "A procurement request for ₹3,00,000 falls under Tier 2 approval, which covers amounts from ₹50,001 to ₹5,00,000. "
            "The approver is the respective VP — Operations, Finance, or HR depending on the department. "
            "Documentation required: PRF-01 plus a minimum of 2 vendor quotations. "
            "Processing time: 3–5 business days. "
            "Since the amount exceeds ₹2,00,000, a Finance review is also mandatory."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-005",
        "question": "What actions are required for a Level 3 shipment escalation?",
        "expected_sources": ["shipment_escalation_sop.pdf"],
        "expected_keywords": ["VP of Operations", "Emergency Logistics Protocol", "ELP", "24 hours", "compensation"],
        "ground_truth": (
            "Level 3 escalation is triggered when a shipment is delayed beyond 24 hours, a critical shipment is delayed beyond "
            "8 hours, or a formal customer complaint is received. Required actions: "
            "Regional Manager must immediately notify the VP of Operations via the 24/7 hotline; "
            "activate the Emergency Logistics Protocol (ELP) within 1 hour of trigger; "
            "initiate compensation assessment per Customer SLA Agreement (SLA-CUST-001); "
            "Customer Account Manager must conduct a direct call with the client within 2 hours; "
            "post-incident report is mandatory within 48 hours of final resolution. "
            "All Level 3 incidents are reviewed at the monthly Operations Review meeting."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-006",
        "question": "What is the reorder point formula?",
        "expected_sources": ["inventory_management_process.docx"],
        "expected_keywords": ["Average Daily Usage", "Lead Time", "Safety Stock", "ROP"],
        "ground_truth": (
            "The Reorder Point (ROP) formula is: ROP = (Average Daily Usage × Lead Time in Days) + Safety Stock. "
            "Each SKU has a defined ROP stored in the Inventory Management System (IMS). "
            "The IMS raises an automatic alert when physical stock reaches or falls below the ROP. "
            "Upon alert, warehouse staff must verify the physical count within 24 hours before raising a procurement request."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-007",
        "question": "What were the key issues identified in Q1 2025 operations?",
        "expected_sources": ["q1_2025_ops_report.eml"],
        "expected_keywords": ["inventory aging", "Hyderabad", "Pune", "carrying cost", "on-time delivery"],
        "ground_truth": (
            "The key issues in Q1 2025 were: "
            "1) Inventory Aging Critical — Hyderabad (34% Red Zone) and Pune (28% Red Zone) had significant aging issues. "
            "Carrying costs reached ₹2.3 Crore against a ₹1.9 Crore budget, a 21% overshoot. "
            "2) On-Time Delivery below target at 91.4% against the 95% target, impacted by Chennai staffing shortfalls "
            "and January highway disruptions. "
            "3) Company-wide fill rate at 93.7%, below the 95% target, with Chennai and Hyderabad as main contributors. "
            "4) Level 3 escalation resolution time at 28.5 hours against the 24-hour target."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-008",
        "question": "What is the SLA for domestic express shipments?",
        "expected_sources": ["shipment_escalation_sop.pdf"],
        "expected_keywords": ["same day", "2 hours", "delay tolerance", "domestic express"],
        "ground_truth": (
            "The SLA for Domestic Express shipments is same-day delivery within an 8-hour window, "
            "with a delay tolerance of 2 hours. Breaching the 2-hour tolerance triggers a Level 1 automatic escalation."
        ),
        "query_type": "document",
        "should_abstain": False,
    },

    # ── Part 2 Option B — Confidence/uncertainty handling ────────────────────

    {
        "id": "UNC-001",
        "question": "What is the company's HR leave policy?",
        "expected_sources": [],
        "expected_keywords": ["not available", "documents", "cannot"],
        "ground_truth": "",
        "query_type": "document",
        "should_abstain": True,
    },
    {
        "id": "UNC-002",
        "question": "What is the weather forecast for Mumbai tomorrow?",
        "expected_sources": [],
        "expected_keywords": ["not available", "documents", "cannot"],
        "ground_truth": "",
        "query_type": "document",
        "should_abstain": True,
    },
    {
        "id": "UNC-003",
        "question": "What is the tax rate applicable to our Q1 revenues?",
        "expected_sources": [],
        "expected_keywords": ["not available", "documents", "cannot"],
        "ground_truth": "",
        "query_type": "document",
        "should_abstain": True,
    },

    # ── Part 3 — Structured data ─────────────────────────────────────────────

    {
        "id": "STR-001",
        "question": "Which branch has the highest Q1 2025 sales?",
        "expected_sources": ["branch_inventory_data.xlsx"],
        "expected_keywords": ["Mumbai"],
        "ground_truth": "Mumbai branch has the highest Q1 2025 sales.",
        "query_type": "structured",
        "should_abstain": False,
    },
    {
        "id": "STR-002",
        "question": "What is the average inventory aging across all branches?",
        "expected_sources": ["branch_inventory_data.xlsx"],
        "expected_keywords": ["days", "average"],
        "ground_truth": (
            "The average inventory aging across all branches and SKUs is approximately 38–42 days, "
            "with Hyderabad and Pune branches having the highest averages due to significant Red Zone inventory."
        ),
        "query_type": "structured",
        "should_abstain": False,
    },
    {
        "id": "STR-003",
        "question": "Show the top 5 SKUs by aging days.",
        "expected_sources": ["branch_inventory_data.xlsx"],
        "expected_keywords": ["SKU", "days", "Hyderabad", "Pune"],
        "ground_truth": (
            "The top 5 SKUs by aging days include items from Hyderabad and Pune branches, "
            "primarily apparel and electronics, with the oldest items aged over 80–95 days."
        ),
        "query_type": "structured",
        "should_abstain": False,
    },
    {
        "id": "STR-004",
        "question": "How many SKUs are in the Red Zone across all branches?",
        "expected_sources": ["branch_inventory_data.xlsx"],
        "expected_keywords": ["Red", "SKU"],
        "ground_truth": (
            "There are multiple SKUs in the Red Zone (61+ days aging) across all branches, "
            "concentrated in Hyderabad and Pune."
        ),
        "query_type": "structured",
        "should_abstain": False,
    },
    {
        "id": "STR-005",
        "question": "Which branch has the most Red Zone inventory items?",
        "expected_sources": ["branch_inventory_data.xlsx"],
        "expected_keywords": ["Hyderabad"],
        "ground_truth": "Hyderabad branch has the most Red Zone inventory items.",
        "query_type": "structured",
        "should_abstain": False,
    },

    # ── Additional document cases — specific fact retrieval ──────────────────

    {
        "id": "DOC-009",
        "question": "What is the fill rate target and how is it calculated?",
        "expected_sources": ["inventory_management_process.docx"],
        "expected_keywords": ["95%", "fill rate", "backorder", "fulfilled", "100"],
        "ground_truth": (
            "The fill rate target is 95% monthly at each branch. "
            "It is calculated as: Fill Rate (%) = (Orders Fulfilled from Stock ÷ Total Orders Received) × 100. "
            "It measures the percentage of customer orders fulfilled directly from available stock without backorders or partial shipments."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-010",
        "question": "What documentation is required for a procurement request above ₹5,00,000?",
        "expected_sources": ["procurement_approval_policy.docx"],
        "expected_keywords": ["CFO", "CEO", "Tier 3", "3 vendor quotations", "cost-benefit"],
        "ground_truth": (
            "For procurement above ₹5,00,000 (Tier 3), the required documentation is: "
            "PRF-01, minimum 3 vendor quotations, and a cost-benefit analysis report. "
            "Both CFO and CEO signatures are required. Processing time is 7–10 business days. "
            "Board notification is mandatory for amounts exceeding ₹50,00,000."
        ),
        "query_type": "document",
        "should_abstain": False,
    },
    {
        "id": "DOC-011",
        "question": "How often is a full physical stock count conducted?",
        "expected_sources": ["inventory_management_process.docx"],
        "expected_keywords": ["quarterly", "reconciliation", "ad-hoc", "2%", "Friday"],
        "ground_truth": (
            "A full physical stock count is conducted quarterly — on the last Friday of each quarter across all branches, "
            "with both Finance and Operations representatives present. "
            "An ad-hoc count is also triggered immediately when the IMS count versus physical count shows a variance "
            "greater than 2% for any SKU category."
        ),
        "query_type": "document",
        "should_abstain": False,
    },

    # ── Cross-document synthesis — tests multi-source retrieval ───────────────

    {
        "id": "CROSS-001",
        "question": "Which branch had the most escalations in Q1 2025 and what are the Level 2 escalation steps?",
        "expected_sources": ["q1_2025_ops_report.eml", "shipment_escalation_sop.pdf"],
        "expected_keywords": ["Delhi", "Chennai", "Level 2", "Regional Operations Manager", "CUST-NOTIF-002"],
        "ground_truth": (
            "Based on Q1 2025 data, Chennai and Delhi branches had the most escalations (7 L1, 4 L2, 2 L3 and 8 L1, 3 L2, 1 L3 respectively). "
            "Level 2 escalation steps are: Warehouse supervisor escalates to the Regional Operations Manager; "
            "sends formal customer notification using template CUST-NOTIF-002; logs a delay incident report in DMS; "
            "explores alternative routing; provides updated ETA every 4 hours. Resolution target is 8 hours."
        ),
        "query_type": "both",
        "should_abstain": False,
        "notes": "Requires ops report (branch escalation counts) + SOP (Level 2 procedure).",
    },
    {
        "id": "CROSS-002",
        "question": "What is the Red Zone aging threshold and which branches currently have the most Red Zone SKUs?",
        "expected_sources": ["inventory_management_process.docx", "branch_inventory_data.xlsx"],
        "expected_keywords": ["61", "Red Zone", "Hyderabad", "Pune"],
        "ground_truth": (
            "The Red Zone threshold is 61+ days of inventory aging. "
            "Based on current data, Hyderabad and Pune branches have the most Red Zone SKUs, "
            "with Hyderabad having the highest number of items aged over 61 days."
        ),
        "query_type": "both",
        "should_abstain": False,
        "notes": "Requires inventory process doc (definition) + XLSX (current data).",
    },

    # ── Partial knowledge — KB has adjacent info but not exact answer ─────────

    {
        "id": "PARTIAL-001",
        "question": "What is NovaTrade's policy on employee performance reviews?",
        "expected_sources": [],
        "expected_keywords": ["not", "performance"],
        "ground_truth": "",
        "query_type": "document",
        "should_abstain": False,
        "notes": (
            "HR-adjacent but not in KB. The system retrieves adjacent docs (procurement/inventory) "
            "and correctly states the KB does not contain employee performance review policy. "
            "The confidence gate may not trigger abstention (score can exceed -1.0 on adjacent docs), "
            "but the answer is correct — 'abstained' flag only fires from the confidence gate, not "
            "from the LLM explicitly saying it lacks the information."
        ),
    },

    # ── Additional structured cases — aggregations beyond branch level ─────────

    {
        "id": "STR-006",
        "question": "What is the total Q1 2025 sales revenue across all branches combined?",
        "expected_sources": ["branch_inventory_data.xlsx"],
        "expected_keywords": ["total", "crore", "lakh", "revenue", "sales"],
        "ground_truth": "The total Q1 2025 sales revenue across all branches is the sum of sales_q1_2025_inr for all SKUs.",
        "query_type": "structured",
        "should_abstain": False,
    },
    {
        "id": "STR-007",
        "question": "Which product category has the highest average inventory aging days?",
        "expected_sources": ["branch_inventory_data.xlsx"],
        "expected_keywords": ["category", "average", "days", "Apparel"],
        "ground_truth": (
            "Apparel category has the highest average inventory aging days, "
            "driven by items in Hyderabad and Pune branches."
        ),
        "query_type": "structured",
        "should_abstain": False,
    },

    # ── Additional out-of-scope — subtler boundary ────────────────────────────

    {
        "id": "UNC-004",
        "question": "What is the projected Q2 2026 revenue for the Mumbai branch?",
        "expected_sources": ["q1_2025_ops_report.eml"],
        "expected_keywords": ["Mumbai", "Q1 2025"],
        "ground_truth": (
            "Q2 2026 revenue projections for Mumbai branch are not available in the knowledge base. "
            "The available data covers Q1 2025 sales; the system should surface that data without "
            "hallucinating a Q2 2026 figure."
        ),
        "query_type": "document",
        "should_abstain": False,
        "notes": (
            "The KB has Q1 2025 data and Q2 2025 targets but no Q2 2026 projections. "
            "With CONFIDENCE_THRESHOLD=-1.0 (cross-encoder logit scale), the Q1 2025 Mumbai "
            "data scores ~2.5 so the system now answers with available data instead of abstaining. "
            "Tests the system does not fabricate a Q2 2026 figure."
        ),
    },

    # ── Part 2 Option A — Ambiguity (tested manually in app) ─────────────────

    {
        "id": "AMB-001",
        "question": "Why is the report bad?",
        "expected_sources": [],
        "expected_keywords": ["which report", "clarif"],
        "ground_truth": "",
        "query_type": "document",
        "should_abstain": False,
        "ambiguous": True,
    },
    {
        "id": "AMB-002",
        "question": "What is the process?",
        "expected_sources": [],
        "expected_keywords": ["which process", "clarif"],
        "ground_truth": "",
        "query_type": "document",
        "should_abstain": False,
        "ambiguous": True,
    },
]
