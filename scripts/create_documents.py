"""
Generates all 5 dummy business documents for the NovaTrade Logistics knowledge base.

Documents created:
  1. shipment_escalation_sop.pdf      — SOP / policy document
  2. procurement_approval_policy.docx — Policy document
  3. inventory_management_process.docx — Process document
  4. q1_2025_ops_report.eml           — Email / communication sample
  5. branch_inventory_data.xlsx        — Excel operational report

Run: python scripts/create_documents.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import DOCUMENTS_DIR

# ── helpers ──────────────────────────────────────────────────────────────────

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ── 1. PDF — Shipment Escalation SOP ─────────────────────────────────────────

def create_sop_pdf():
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    )

    path = os.path.join(DOCUMENTS_DIR, "shipment_escalation_sop.pdf")
    doc = SimpleDocTemplate(
        path, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title", parent=styles["Title"], fontSize=16, spaceAfter=6,
        textColor=colors.HexColor("#1a237e")
    )
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=13, spaceBefore=14, spaceAfter=4)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, spaceBefore=10, spaceAfter=3)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=15, spaceAfter=6)
    meta = ParagraphStyle("Meta", parent=styles["Normal"], fontSize=9, textColor=colors.grey)

    story = []

    # Header
    story.append(Paragraph("NovaTrade Logistics", title_style))
    story.append(Paragraph("Shipment Escalation Standard Operating Procedure", h1))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1a237e")))
    story.append(Spacer(1, 6))

    meta_data = [
        ["Document ID:", "SOP-OPS-001", "Version:", "2.3"],
        ["Effective Date:", "January 1, 2025", "Last Reviewed:", "December 15, 2024"],
        ["Owner:", "VP of Operations", "Classification:", "Internal"],
    ]
    meta_table = Table(meta_data, colWidths=[3.5*cm, 5.5*cm, 3.5*cm, 5.5*cm])
    meta_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.grey),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 12))

    # Section 1
    story.append(Paragraph("1. PURPOSE AND SCOPE", h1))
    story.append(Paragraph(
        "This SOP defines escalation procedures for delayed, damaged, or lost shipments within "
        "NovaTrade Logistics operations. It applies to all operational staff, warehouse supervisors, "
        "regional managers, and the executive team across all 6 branches: Mumbai, Delhi, Bangalore, "
        "Chennai, Hyderabad, and Pune.", body
    ))

    # Section 2
    story.append(Paragraph("2. DEFINITIONS", h1))
    defs = [
        ("2.1 Delayed Shipment:", "Any shipment that has not reached its destination within the committed delivery window."),
        ("2.2 Critical Shipment:", "High-priority shipments flagged by the customer or containing time-sensitive, perishable, or high-value goods."),
        ("2.3 Escalation Level:", "The tier of organisational response triggered based on the delay duration and shipment type."),
        ("2.4 TMS:", "Transport Management System — primary platform for shipment tracking and delay logging."),
        ("2.5 ELP:", "Emergency Logistics Protocol — activated for Level 3 escalations."),
    ]
    for term, defn in defs:
        story.append(Paragraph(f"<b>{term}</b> {defn}", body))

    # Section 3
    story.append(Paragraph("3. ESCALATION LEVELS AND TRIGGERS", h1))

    story.append(Paragraph("3.1 Level 1 Escalation (1–4 Hours Delay)", h2))
    story.append(Paragraph("<b>Trigger:</b> Shipment delayed by 1–4 hours beyond committed delivery time.", body))
    story.append(Paragraph("<b>Required Actions:</b>", body))
    l1_actions = [
        "Warehouse staff must log the delay in TMS within 30 minutes of detection.",
        "Notify the immediate Warehouse Supervisor via internal messaging system.",
        "Attempt contact with the delivery driver or logistics partner.",
        "Update the customer via automated SMS/email with a revised ETA.",
        "Document the root cause (traffic, vehicle breakdown, customs, etc.).",
    ]
    for a in l1_actions:
        story.append(Paragraph(f"• {a}", body))
    story.append(Paragraph("<b>Responsible Party:</b> Warehouse Staff", body))
    story.append(Paragraph("<b>Resolution Target:</b> Within 2 hours of trigger.", body))
    story.append(Paragraph("<b>Escalation Contact:</b> ops-l1@novatrade.com | +91-22-4001-1100", body))

    story.append(Paragraph("3.2 Level 2 Escalation (4–24 Hours Delay)", h2))
    story.append(Paragraph("<b>Trigger:</b> Shipment delayed beyond 4 hours with no resolution from Level 1, OR any Critical Shipment delayed beyond 2 hours.", body))
    story.append(Paragraph("<b>Required Actions:</b>", body))
    l2_actions = [
        "Warehouse Supervisor must escalate to the Regional Operations Manager immediately.",
        "Send formal customer notification via email using Template CUST-NOTIF-002.",
        "Log a delay incident report in the Document Management System (DMS).",
        "Explore alternative routing options or backup carrier partnerships.",
        "Provide updated ETA to customer every 4 hours until resolution.",
        "Initiate root cause analysis and document findings.",
    ]
    for a in l2_actions:
        story.append(Paragraph(f"• {a}", body))
    story.append(Paragraph("<b>Responsible Party:</b> Warehouse Supervisor", body))
    story.append(Paragraph("<b>Resolution Target:</b> Within 8 hours of Level 2 trigger.", body))
    story.append(Paragraph("<b>Escalation Contact:</b> regional-ops@novatrade.com | +91-22-4001-1200", body))

    story.append(Paragraph("3.3 Level 3 Escalation (24+ Hours Delay)", h2))
    story.append(Paragraph("<b>Trigger:</b> Shipment delayed beyond 24 hours OR a Critical Shipment delayed beyond 8 hours OR customer-initiated formal complaint.", body))
    story.append(Paragraph("<b>Required Actions:</b>", body))
    l3_actions = [
        "Regional Manager must immediately notify the VP of Operations (24/7 hotline).",
        "Activate the Emergency Logistics Protocol (ELP) within 1 hour of trigger.",
        "Initiate compensation assessment per Customer SLA Agreement (Doc: SLA-CUST-001).",
        "Customer Account Manager to conduct a direct call with the client within 2 hours.",
        "Post-incident report is mandatory within 48 hours of final resolution.",
        "All Level 3 incidents are reviewed at the monthly Operations Review meeting.",
    ]
    for a in l3_actions:
        story.append(Paragraph(f"• {a}", body))
    story.append(Paragraph("<b>Responsible Party:</b> Regional Operations Manager", body))
    story.append(Paragraph("<b>Resolution Target:</b> Best effort; hourly customer updates mandatory.", body))
    story.append(Paragraph("<b>Escalation Contact:</b> vp-ops@novatrade.com | +91-22-4001-1300 (24/7 hotline)", body))

    # Section 4
    story.append(Paragraph("4. ROLES AND RESPONSIBILITIES", h1))
    roles = [
        ("4.1 Warehouse Staff", "Initial delay detection, TMS logging, driver/carrier communication, Level 1 customer update."),
        ("4.2 Warehouse Supervisor", "Level 1→2 escalation management, team coordination, DMS incident report."),
        ("4.3 Regional Operations Manager", "Level 2→3 escalation oversight, cross-regional coordination, alternative routing decisions."),
        ("4.4 VP of Operations", "Level 3 oversight, executive customer communication, ELP activation approval."),
        ("4.5 Customer Account Manager", "Customer relationship management during delays, compensation negotiation."),
        ("4.6 Finance Team", "Compensation calculation and processing per SLA-CUST-001."),
    ]
    for role, resp in roles:
        story.append(Paragraph(f"<b>{role}:</b> {resp}", body))

    # Section 5
    story.append(Paragraph("5. SLA COMMITMENTS", h1))
    sla_data = [
        ["Service Type", "Committed Window", "Delay Tolerance", "Auto-Escalation"],
        ["Domestic Standard", "Next business day", "4 hours", "Level 1"],
        ["Domestic Express", "Same day (8h window)", "2 hours", "Level 1"],
        ["International Standard", "3–5 business days", "24 hours", "Level 2"],
        ["International Express", "1–2 business days", "8 hours", "Level 2"],
        ["Critical / Cold Chain", "As agreed per contract", "1 hour", "Level 3"],
    ]
    sla_table = Table(sla_data, colWidths=[4.5*cm, 4*cm, 3.5*cm, 3.5*cm])
    sla_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(sla_table)

    # Section 6
    story.append(Paragraph("6. COMMUNICATION TEMPLATES", h1))
    templates = [
        ("CUST-NOTIF-001 (Level 1):", "Brief delay notification with revised ETA. Tone: informational."),
        ("CUST-NOTIF-002 (Level 2):", "Formal apology, incident reference number, revised timeline, and next update commitment. Tone: apologetic and proactive."),
        ("CUST-NOTIF-003 (Level 3):", "Executive-level communication on company letterhead, compensation offer per SLA, dedicated point of contact assigned. Tone: formal and accountable."),
    ]
    for tmpl, desc in templates:
        story.append(Paragraph(f"<b>{tmpl}</b> {desc}", body))

    # Section 7
    story.append(Paragraph("7. DOCUMENT CONTROL", h1))
    story.append(Paragraph(
        "This document is reviewed quarterly. All changes require approval by the VP of Operations "
        "and must be logged in the Change Register (Appendix A). Printed copies are uncontrolled. "
        "The master copy is maintained in the DMS under SOP-OPS-001.", body
    ))

    doc.build(story)
    print(f"  Created: {path}")


# ── 2. DOCX — Procurement Approval Policy ─────────────────────────────────────

def create_procurement_policy_docx():
    from docx import Document
    from docx.shared import Pt, RGBColor, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    path = os.path.join(DOCUMENTS_DIR, "procurement_approval_policy.docx")
    doc = Document()

    # Margins
    for section in doc.sections:
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    def add_title(text):
        p = doc.add_heading(text, level=0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.runs[0]
        run.font.size = Pt(16)
        run.font.color.rgb = RGBColor(0x1a, 0x23, 0x7e)

    def add_h1(text):
        h = doc.add_heading(text, level=1)
        h.runs[0].font.color.rgb = RGBColor(0x1a, 0x23, 0x7e)

    def add_h2(text):
        h = doc.add_heading(text, level=2)
        h.runs[0].font.color.rgb = RGBColor(0x28, 0x3c, 0x93)

    def add_body(text):
        p = doc.add_paragraph(text)
        p.runs[0].font.size = Pt(10) if p.runs else None

    def add_bullet(text):
        doc.add_paragraph(text, style="List Bullet")

    add_title("NovaTrade Logistics")
    doc.add_paragraph("Procurement Approval Policy").alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Metadata table
    table = doc.add_table(rows=3, cols=4)
    table.style = "Table Grid"
    meta = [
        ["Document ID:", "POL-FIN-003", "Version:", "1.7"],
        ["Effective Date:", "April 1, 2025", "Last Reviewed:", "March 20, 2025"],
        ["Owner:", "CFO / Finance", "Classification:", "Internal"],
    ]
    for i, row_data in enumerate(meta):
        row = table.rows[i]
        for j, val in enumerate(row_data):
            cell = row.cells[j]
            cell.text = val
            run = cell.paragraphs[0].runs[0]
            run.font.size = Pt(9)
            if j % 2 == 0:
                run.bold = True

    doc.add_paragraph()

    add_h1("1. PURPOSE")
    add_body(
        "This policy establishes the framework for procurement request approvals at NovaTrade Logistics, "
        "ensuring financial control, regulatory compliance, and operational efficiency across all branches."
    )

    add_h1("2. SCOPE")
    add_body(
        "Applies to all employees initiating procurement requests for goods, services, or vendor contracts "
        "across all NovaTrade Logistics branches and the corporate office."
    )

    add_h1("3. APPROVAL TIERS")

    add_h2("3.1 Tier 1 — Department Level (Up to ₹50,000)")
    add_bullet("Approver: Department Head")
    add_bullet("Processing Time: 2 business days")
    add_bullet("Required Documentation: Purchase Requisition Form PRF-01")
    add_bullet("Vendor quotation not required for amounts below ₹25,000")
    add_bullet("Single vendor acceptable if amount is under ₹25,000")

    add_h2("3.2 Tier 2 — VP Level (₹50,001 to ₹5,00,000)")
    add_bullet("Approver: Respective VP (Operations / Finance / HR depending on department)")
    add_bullet("Processing Time: 3–5 business days")
    add_bullet("Required Documentation: PRF-01 + minimum 2 vendor quotations")
    add_bullet("Finance review is mandatory for amounts above ₹2,00,000")
    add_bullet("Preferred vendor list (PVL) must be referenced before seeking new vendors")

    add_h2("3.3 Tier 3 — Executive Level (Above ₹5,00,000)")
    add_bullet("Approvers: CFO AND CEO — both signatures required")
    add_bullet("Processing Time: 7–10 business days")
    add_bullet("Required Documentation: PRF-01 + minimum 3 vendor quotations + cost-benefit analysis report")
    add_bullet("Board notification is mandatory for any procurement exceeding ₹50,00,000")
    add_bullet("Legal review required for all multi-year contracts or service agreements")

    add_h1("4. STANDARD APPROVAL WORKFLOW")
    steps = [
        "Step 1: Requestor submits PRF-01 via the procurement portal (portal.novatrade.com/procurement).",
        "Step 2: Direct manager reviews the business justification and approves within 24 hours.",
        "Step 3: Procurement team validates vendor credentials and reviews submitted quotations.",
        "Step 4: Financial compliance check is conducted (mandatory for all amounts above ₹1,00,000).",
        "Step 5: Tier-appropriate approver reviews the full package and approves or rejects with comments.",
        "Step 6: Upon approval, the Finance team generates a Purchase Order (PO) within 1 business day.",
        "Step 7: Goods or services are received and verified against the PO by the requestor.",
        "Step 8: Verified invoice is processed by Finance; payment released within 30-day standard terms.",
    ]
    for step in steps:
        add_bullet(step)

    add_h1("5. EMERGENCY PROCUREMENT")
    add_body(
        "In situations requiring immediate procurement (e.g., critical system failure, safety emergency, "
        "operations stoppage), the following expedited process applies:"
    )
    add_bullet("Verbal approval from the relevant VP is acceptable as an initial authorisation.")
    add_bullet("PRF-01 must be formally submitted within 24 hours of verbal approval.")
    add_bullet("All post-purchase documentation must be completed within 72 hours.")
    add_bullet("The Finance Director must be notified for any emergency purchase above ₹1,00,000.")
    add_bullet("Emergency purchases are reviewed at the next monthly finance review.")

    add_h1("6. VENDOR SELECTION CRITERIA")
    add_body(
        "All vendors must be registered in the NovaTrade Vendor Management System (VMS) before a PO can "
        "be issued. New vendor onboarding takes 5–7 business days. Vendor evaluation criteria:"
    )
    criteria = [
        ("Price Competitiveness", "30%", "Compared against market benchmark and competing quotations"),
        ("Quality and Reliability History", "30%", "Past performance score in VMS; minimum score 3.5/5"),
        ("Delivery Timeline", "20%", "Ability to meet required delivery schedule"),
        ("Compliance and Certifications", "20%", "GST registration, ISO certs, DPDP compliance where applicable"),
    ]
    tbl = doc.add_table(rows=len(criteria)+1, cols=3)
    tbl.style = "Table Grid"
    headers = ["Criterion", "Weight", "Notes"]
    for j, h in enumerate(headers):
        tbl.rows[0].cells[j].text = h
        tbl.rows[0].cells[j].paragraphs[0].runs[0].bold = True
    for i, (crit, weight, note) in enumerate(criteria):
        row = tbl.rows[i+1]
        row.cells[0].text = crit
        row.cells[1].text = weight
        row.cells[2].text = note

    doc.add_paragraph()

    add_h1("7. RESTRICTED ITEM CATEGORIES")
    add_body("The following categories require additional Legal or Compliance review regardless of amount:")
    restricted = [
        "IT hardware, software licences, and SaaS subscriptions",
        "Legal and professional advisory services",
        "Construction, facility modification, and civil works",
        "Data processing agreements (DPDP Act 2023 compliance required)",
        "Outsourced staffing or manpower contracts",
    ]
    for r in restricted:
        add_bullet(r)

    add_h1("8. POLICY VIOLATIONS AND EXCEPTIONS")
    add_body(
        "Procurement conducted outside this policy is subject to disciplinary action up to and including "
        "termination. All policy exceptions must be approved in writing by the CFO and documented in the "
        "Policy Exception Register maintained by the Finance team."
    )

    doc.save(path)
    print(f"  Created: {path}")


# ── 3. DOCX — Inventory Management Process ───────────────────────────────────

def create_inventory_process_docx():
    from docx import Document
    from docx.shared import Pt, RGBColor, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    path = os.path.join(DOCUMENTS_DIR, "inventory_management_process.docx")
    doc = Document()

    for section in doc.sections:
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    def add_h1(text):
        h = doc.add_heading(text, level=1)
        h.runs[0].font.color.rgb = RGBColor(0x1a, 0x23, 0x7e)

    def add_h2(text):
        h = doc.add_heading(text, level=2)
        h.runs[0].font.color.rgb = RGBColor(0x28, 0x3c, 0x93)

    def add_body(text):
        doc.add_paragraph(text)

    def add_bullet(text):
        doc.add_paragraph(text, style="List Bullet")

    t = doc.add_heading("NovaTrade Logistics", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.runs[0].font.color.rgb = RGBColor(0x1a, 0x23, 0x7e)
    sub = doc.add_paragraph("Inventory Management Process Document")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER

    table = doc.add_table(rows=3, cols=4)
    table.style = "Table Grid"
    meta = [
        ["Document ID:", "PROC-OPS-007", "Version:", "3.1"],
        ["Effective Date:", "January 15, 2025", "Last Reviewed:", "January 10, 2025"],
        ["Owner:", "Supply Chain Director", "Classification:", "Internal"],
    ]
    for i, row_data in enumerate(meta):
        row = table.rows[i]
        for j, val in enumerate(row_data):
            row.cells[j].text = val
            run = row.cells[j].paragraphs[0].runs[0]
            run.font.size = Pt(9)
            if j % 2 == 0:
                run.bold = True
    doc.add_paragraph()

    add_h1("1. OVERVIEW")
    add_body(
        "This document defines the inventory management processes, Key Performance Indicators (KPIs), "
        "and operational procedures for all NovaTrade Logistics warehouses. It is the primary reference "
        "for Warehouse Managers, Supply Chain Managers, and branch operations teams."
    )

    add_h1("2. KEY PERFORMANCE INDICATORS (KPIs)")

    add_h2("2.1 Inventory Aging")
    add_body(
        "Definition: The number of calendar days an SKU has been held in the warehouse since its date "
        "of entry, without being dispatched or sold."
    )
    add_body("Calculation: Inventory Aging (days) = Current Date − Date of Warehouse Entry")
    add_body("Classification zones and required actions:")
    add_bullet("Green Zone (0–30 days): Healthy stock level. No action required. Normal operations continue.")
    add_bullet(
        "Amber Zone (31–60 days): Monitor closely. Warehouse Manager must flag to Supply Chain team. "
        "Explore inter-branch transfer or promotional pricing. Document in weekly aging report."
    )
    add_bullet(
        "Red Zone (61+ days): Critical status. Mandatory escalation to Supply Chain Director. "
        "Resolution options: inter-branch transfer, markdown (max 40% without VP approval), "
        "vendor return, or write-off (amounts above ₹2,00,000 require CFO approval)."
    )
    add_body("Reporting Frequency: Every Monday by 9:00 AM (automated from IMS).")
    add_body("KPI Owner: Warehouse Manager (branch level); Supply Chain Manager (company level).")

    add_h2("2.2 Stock Turnover Ratio")
    add_body(
        "Definition: Measures how efficiently inventory is being converted into sales or dispatched."
    )
    add_body("Calculation: Stock Turnover Ratio = Cost of Goods Sold ÷ Average Inventory Value")
    add_body("Target: Minimum 4.0× per quarter across all branches.")
    add_body("Reporting Frequency: Monthly (last working day of each month).")

    add_h2("2.3 Reorder Point (ROP)")
    add_body(
        "Definition: The inventory level at which a replenishment order must be placed to avoid "
        "stockout before the next delivery arrives."
    )
    add_body(
        "Calculation: ROP = (Average Daily Usage × Lead Time in Days) + Safety Stock\n"
        "Each SKU has a defined ROP stored in the Inventory Management System (IMS). "
        "The IMS raises an automatic alert when physical stock reaches or falls below the ROP."
    )

    add_h2("2.4 Fill Rate")
    add_body(
        "Definition: Percentage of customer orders fulfilled directly from available stock without "
        "backorders or partial shipments."
    )
    add_body("Calculation: Fill Rate (%) = (Orders Fulfilled from Stock ÷ Total Orders Received) × 100")
    add_body("Target: ≥ 95% monthly at each branch.")

    add_h2("2.5 Carrying Cost Ratio")
    add_body(
        "Definition: Total annual cost of holding inventory (storage, handling, insurance, obsolescence) "
        "expressed as a percentage of average inventory value."
    )
    add_body("Target: ≤ 18% of average inventory value per year.")

    add_h1("3. INVENTORY AGING PROCESS")

    add_h2("3.1 Weekly Aging Review")
    add_body("Every Monday, the Warehouse Manager must:")
    add_bullet("Run the Aging Report from IMS (Report: IMS-RPT-AGE-001).")
    add_bullet("Identify all Amber Zone and Red Zone SKUs.")
    add_bullet("Submit the aging exception report to the Supply Chain Manager by 9:00 AM.")
    add_bullet("For all Red Zone items, propose a resolution option with justification.")

    add_h2("3.2 Amber Zone Resolution Workflow")
    add_bullet("Alert the relevant Sales or Business Development team for promotion opportunities.")
    add_bullet("Check 30-day demand forecast in IMS; if trending downward, initiate inter-branch transfer request.")
    add_bullet("Document action taken or rationale for no action in IMS notes field.")
    add_bullet("No mandatory escalation required, but all Amber items must be tracked weekly.")

    add_h2("3.3 Red Zone Resolution Workflow")
    add_bullet("Mandatory escalation to Supply Chain Director within 24 hours of Red Zone classification.")
    add_bullet(
        "Resolution options (in order of preference): "
        "(a) Inter-branch transfer to a branch with higher demand, "
        "(b) Markdown — standard up to 25%; up to 40% with VP approval, "
        "(c) Vendor return if contractually permitted, "
        "(d) Write-off — requires CFO approval for amounts above ₹2,00,000."
    )
    add_bullet("All resolution decisions must be logged in DMS within 48 hours.")

    add_h1("4. REORDER PROCESS")
    steps = [
        "Step 1: IMS triggers a reorder alert when stock hits or falls below the defined ROP.",
        "Step 2: Warehouse staff verifies physical count against IMS figure within 24 hours of alert.",
        "Step 3: If physical count confirms low stock, submit procurement request via PRF-01 (per POL-FIN-003).",
        "Step 4: Approved vendor notified; expected delivery date and quantity confirmed in PO.",
        "Step 5: Goods received at warehouse — physical inspection conducted within 4 hours of arrival.",
        "Step 6: IMS updated with new stock entry; aging clock starts from date of warehouse entry.",
    ]
    for s in steps:
        add_bullet(s)

    add_h1("5. STOCK RECONCILIATION")
    add_body("Full physical stock count is mandatory in two scenarios:")
    add_bullet(
        "Scheduled Quarterly Reconciliation: Last Friday of each quarter across all branches. "
        "Both Finance and Operations representatives must be present."
    )
    add_bullet(
        "Ad-hoc Reconciliation: Triggered immediately when IMS count versus physical count shows "
        "a variance greater than 2% for any SKU category."
    )
    add_body(
        "Reconciliation variances above 1% require a formal investigation report within 5 business days, "
        "submitted to the Supply Chain Director and Finance team."
    )

    add_h1("6. INTER-BRANCH TRANSFER PROCESS")
    add_bullet("Transfer Order raised in IMS by Supply Chain Manager after reallocation approval.")
    add_bullet("Sending branch confirms available stock and initiates packing within 24 hours.")
    add_bullet("Transit is tracked in TMS; estimated transit time is 1–3 business days within the same region.")
    add_bullet("Receiving branch must acknowledge physical receipt within 24 hours of delivery.")
    add_bullet("IMS inventory balances updated in real-time during transfer.")

    add_h1("7. REPORTING SCHEDULE")
    report_data = [
        ["Report", "Frequency", "Owner", "Recipient"],
        ["Stock Level Dashboard", "Daily (automated)", "IMS System", "Warehouse Manager"],
        ["Inventory Aging Report", "Weekly (Monday)", "Warehouse Manager", "Supply Chain Manager"],
        ["KPI Dashboard (Turnover, Fill Rate, Carrying Cost)", "Monthly", "Supply Chain Manager", "VP Operations"],
        ["Full Reconciliation Report", "Quarterly", "Finance + Operations", "CFO, VP Operations"],
        ["Red Zone Exception Report", "As triggered", "Supply Chain Director", "VP Operations, CFO"],
    ]
    tbl = doc.add_table(rows=len(report_data), cols=4)
    tbl.style = "Table Grid"
    for i, row_data in enumerate(report_data):
        row = tbl.rows[i]
        for j, val in enumerate(row_data):
            row.cells[j].text = val
            run = row.cells[j].paragraphs[0].runs[0]
            run.font.size = Pt(9)
            if i == 0:
                run.bold = True

    doc.save(path)
    print(f"  Created: {path}")


# ── 4. EML — Q1 2025 Operations Report Email ─────────────────────────────────

def create_ops_report_eml():
    path = os.path.join(DOCUMENTS_DIR, "q1_2025_ops_report.eml")
    content = """From: arun.mehta@novatrade.com
To: leadership-team@novatrade.com
CC: finance@novatrade.com; supply-chain@novatrade.com; branch-managers@novatrade.com
Subject: Q1 2025 Operations Summary — NovaTrade Logistics
Date: Tue, 8 Apr 2025 09:15:00 +0530
MIME-Version: 1.0
Content-Type: text/plain; charset=UTF-8

Dear Leadership Team,

Please find below the Q1 2025 Operations Summary for NovaTrade Logistics, covering performance
across all 6 branches for the period January 1 – March 31, 2025. A detailed slide deck has been
shared via the DMS (Ref: DMS-RPT-Q1-2025-OPS) ahead of the Q1 Review Meeting on April 10, 2025.

─────────────────────────────────────────────────────────────────────────────────────
EXECUTIVE SUMMARY
─────────────────────────────────────────────────────────────────────────────────────

Q1 2025 delivered strong revenue growth of 14% YoY, driven by Mumbai and Delhi branch performance.
However, inventory aging at our Hyderabad and Pune branches remains a critical concern, with
carrying costs exceeding budget by 21%. Immediate corrective action is underway.

─────────────────────────────────────────────────────────────────────────────────────
FINANCIAL HIGHLIGHTS
─────────────────────────────────────────────────────────────────────────────────────

Total Q1 Revenue:          ₹18.7 Crore   (vs ₹16.4 Crore Q1 2024,  +14.0% YoY)
Total Operating Cost:      ₹12.1 Crore   (vs ₹11.1 Crore Q1 2024,  +9.0% YoY)
EBITDA:                    ₹6.6 Crore    (Margin: 35.2% vs 32.8% Q1 2024)
Inventory Carrying Cost:   ₹2.3 Crore    (Budget: ₹1.9 Crore, +21% over budget)

─────────────────────────────────────────────────────────────────────────────────────
BRANCH PERFORMANCE — Q1 2025
─────────────────────────────────────────────────────────────────────────────────────

MUMBAI BRANCH — Top Performer
  Revenue:               ₹5.1 Crore
  Stock Turnover Ratio:  5.2x  (target ≥4.0x) ✔
  Fill Rate:             96.8%  (target ≥95%)  ✔
  Inventory Aging (Red Zone %): 4%             ✔
  Escalations:           L1: 6,  L2: 1,  L3: 0
  Notes: Consistently outperforming all KPIs. Best-in-class aging management.

DELHI BRANCH
  Revenue:               ₹4.2 Crore
  Stock Turnover Ratio:  4.6x                  ✔
  Fill Rate:             94.1%                 ✗ (just below 95% target)
  Inventory Aging (Red Zone %): 9%             ✔
  Escalations:           L1: 8,  L2: 3,  L3: 1
  Notes: 3 Level 2 escalations in January due to NH-44 highway disruption. All resolved within
         SLA. Fill rate dip attributed to unexpected demand spike in Feb. Improvement expected in Q2.

BANGALORE BRANCH
  Revenue:               ₹3.8 Crore
  Stock Turnover Ratio:  4.8x                  ✔
  Fill Rate:             97.3%                 ✔
  Inventory Aging (Red Zone %): 7%             ✔
  Escalations:           L1: 5,  L2: 2,  L3: 0
  Notes: Significant improvement in aging management. Red Zone reduced from 18% in Q4 2024 to 7%.
         Commendable performance by the Bangalore Warehouse Manager (Ravi Shankar).

CHENNAI BRANCH
  Revenue:               ₹2.9 Crore
  Stock Turnover Ratio:  3.9x                  ✗ (below 4.0x target)
  Fill Rate:             91.2%                 ✗
  Inventory Aging (Red Zone %): 15%            ✗
  Escalations:           L1: 7,  L2: 4,  L3: 2
  Notes: Staffing shortfall (8 vacant warehouse positions since Dec 2024) significantly impacted
         operations in Q1. Hiring plan approved — 12 new warehouse staff joining by May 15, 2025.
         Expect KPI recovery in Q2 after onboarding.

HYDERABAD BRANCH — Critical Watch
  Revenue:               ₹1.8 Crore
  Stock Turnover Ratio:  2.7x                  ✗
  Fill Rate:             89.4%                 ✗
  Inventory Aging (Red Zone %): 34%            ✗  CRITICAL
  Escalations:           L1: 4,  L2: 1,  L3: 1
  Notes: Highest Red Zone percentage in the network. Supply Chain Director has initiated a full
         inventory review. Inter-branch transfer of ₹45 Lakh worth of inventory to Mumbai approved
         on April 5. Markdown of select SKUs approved (up to 25%). Expect improvement by Q2 end.

PUNE BRANCH — Ramping (Opened Oct 2024)
  Revenue:               ₹0.9 Crore
  Stock Turnover Ratio:  3.1x                  ✗  (expected during ramp-up)
  Fill Rate:             88.7%                 ✗  (expected during ramp-up)
  Inventory Aging (Red Zone %): 28%            ✗
  Escalations:           L1: 1,  L2: 1,  L3: 0
  Notes: Newest branch, still in ramp-up phase. Initial over-procurement contributed to aging.
         Markdown approved (up to 25% discount on Red Zone SKUs). Branch expected to stabilise
         by Q3 2025.

─────────────────────────────────────────────────────────────────────────────────────
COMPANY-WIDE OPERATIONAL METRICS — Q1 2025
─────────────────────────────────────────────────────────────────────────────────────

On-Time Delivery Rate:          91.4%  (target 95%) ✗
Total Shipment Escalations:     47     (L1: 31,  L2: 12,  L3: 4)
Avg Escalation Resolution Time: L1: 1.8h  |  L2: 6.2h  |  L3: 28.5h (target 24h) ✗
Company-Wide Fill Rate:         93.7%  (target ≥95%) ✗
Inventory Red Zone (%):         18.3%  (target <10%) ✗
Stock Turnover Ratio (avg):     4.05x  (target ≥4.0x) ✔ (marginal)

─────────────────────────────────────────────────────────────────────────────────────
KEY ISSUES AND CORRECTIVE ACTIONS
─────────────────────────────────────────────────────────────────────────────────────

ISSUE 1: INVENTORY AGING — CRITICAL (Hyderabad & Pune)
  Action:  Inter-branch transfers approved. Reallocation plan due April 15.
  Owner:   Priya Nair, Supply Chain Director
  Target:  Red Zone below 15% company-wide by end of Q2 2025.

ISSUE 2: ON-TIME DELIVERY BELOW TARGET
  Action:  Chennai hiring accelerated. Backup carrier MOUs being negotiated for highway-prone routes.
  Owner:   Arun Mehta, VP Operations
  Target:  92%+ by end of April; 95%+ by end of Q2.

ISSUE 3: CARRYING COSTS ABOVE BUDGET
  Action:  Linked to aging resolution above. Storage utilisation review underway.
  Owner:   Vikram Shah, CFO
  Target:  Return to ₹1.9 Crore run-rate by Q2.

ISSUE 4: LEVEL 3 ESCALATION RESOLUTION TIME (28.5h vs 24h target)
  Action:  ELP process review scheduled. Regional managers refresher training in April.
  Owner:   Arun Mehta, VP Operations

─────────────────────────────────────────────────────────────────────────────────────
Q2 2025 TARGETS
─────────────────────────────────────────────────────────────────────────────────────

Revenue Target:          ₹21 Crore (+12% QoQ)
On-Time Delivery:        95%+
Fill Rate:               95%+
Red Zone Inventory:      <10% company-wide
Key Initiatives:
  • Automated IMS reorder alerts rollout to all branches — completion by May 31, 2025
  • Chennai branch full staffing by May 15, 2025
  • Hyderabad and Pune inventory normalisation by June 30, 2025
  • Carrier diversification programme — 2 new backup carriers to be onboarded by Q2 end

─────────────────────────────────────────────────────────────────────────────────────

Please review the attached detailed branch performance decks and raise any questions at the
Q1 Review Meeting on Thursday, April 10, 2025 at 3:00 PM IST (Conference Room B, HO / Teams link
shared separately).

Regards,

Arun Mehta
VP of Operations, NovaTrade Logistics
arun.mehta@novatrade.com
+91-98200-11234
NovaTrade Logistics Pvt. Ltd., Nariman Point, Mumbai 400 021
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  Created: {path}")


# ── 5. XLSX — Branch Inventory & Sales Data ───────────────────────────────────

def create_inventory_xlsx():
    import pandas as pd

    path = os.path.join(DOCUMENTS_DIR, "branch_inventory_data.xlsx")

    data = [
        # Mumbai — healthy inventory
        ("Mumbai", "SKU-MUM-001", "Industrial Conveyor Belt 50m", "Industrial",     220, 12,  8_40_000, 50,  "2025-03-01"),
        ("Mumbai", "SKU-MUM-002", "HDPE Packing Drums 200L",       "Industrial",     410, 8,   6_20_000, 100, "2025-03-15"),
        ("Mumbai", "SKU-MUM-003", "Hand Sanitiser 5L (Case of 12)","FMCG",           680, 18,  4_80_000, 150, "2025-02-20"),
        ("Mumbai", "SKU-MUM-004", "Laptop 15in Core i7",           "Electronics",    95,  22,  21_50_000,20,  "2025-03-05"),
        ("Mumbai", "SKU-MUM-005", "Paracetamol 500mg (Box/1000)",  "Pharma",         300, 5,   3_60_000, 75,  "2025-03-20"),
        # Delhi — mostly healthy, 1 amber
        ("Delhi",  "SKU-DEL-001", "Steel Shelving Unit 2m",        "Industrial",     160, 25,  5_10_000, 40,  "2025-02-28"),
        ("Delhi",  "SKU-DEL-002", "Printer Toner Cartridge HP",    "Electronics",    245, 38,  2_94_000, 60,  "2025-02-01"),  # amber
        ("Delhi",  "SKU-DEL-003", "Cotton Safety Gloves (Pair)",   "Industrial",     800, 14,  1_60_000, 200, "2025-03-10"),
        ("Delhi",  "SKU-DEL-004", "Bottled Water 1L (Case/24)",    "FMCG",           550, 10,  2_75_000, 120, "2025-03-18"),
        ("Delhi",  "SKU-DEL-005", "Formal Shirt (Assorted Sizes)", "Apparel",        340, 20,  3_40_000, 80,  "2025-03-02"),
        # Bangalore — good, low aging
        ("Bangalore","SKU-BLR-001","Server Rack 42U Cabinet",       "Electronics",    30,  19,  9_00_000, 10,  "2025-03-12"),
        ("Bangalore","SKU-BLR-002","Vitamin C Tablets 1000mg/Btl",  "Pharma",         620, 11,  1_86_000, 150, "2025-03-22"),
        ("Bangalore","SKU-BLR-003","Cardboard Box 12x10x8in",       "Industrial",     2000,7,   1_00_000, 500, "2025-03-25"),
        ("Bangalore","SKU-BLR-004","Running Shoes (Assorted)",      "Apparel",        180, 28,  5_40_000, 50,  "2025-02-25"),
        ("Bangalore","SKU-BLR-005","UPS 1kVA",                      "Electronics",    75,  15,  7_50_000, 20,  "2025-03-08"),
        # Chennai — mixed, some amber/red
        ("Chennai", "SKU-CHN-001", "Air Purifier HEPA 400sqft",    "Electronics",    55,  45,  3_85_000, 15,  "2025-01-20"),  # amber
        ("Chennai", "SKU-CHN-002", "Instant Noodles (Case/48)",    "FMCG",           420, 18,  2_52_000, 100, "2025-03-05"),
        ("Chennai", "SKU-CHN-003", "Yoga Mat 6mm",                 "Apparel",        130, 72,  1_56_000, 30,  "2024-12-28"),  # red
        ("Chennai", "SKU-CHN-004", "Oral Rehydration Salts",       "Pharma",         380, 22,  1_52_000, 100, "2025-02-15"),
        ("Chennai", "SKU-CHN-005", "Electric Kettle 1.5L",         "Electronics",    90,  58,  2_70_000, 25,  "2025-01-05"),  # amber
        # Hyderabad — critical aging
        ("Hyderabad","SKU-HYD-001","Winter Jacket (Assorted)",     "Apparel",        280, 88,  2_24_000, 50,  "2024-12-05"),  # red
        ("Hyderabad","SKU-HYD-002","Coffee Maker 1L",              "Electronics",    110, 75,  3_30_000, 25,  "2024-12-20"),  # red
        ("Hyderabad","SKU-HYD-003","Packing Tape 50m (Roll)",      "Industrial",     900, 31,  90_000,   200, "2025-02-01"),  # amber
        ("Hyderabad","SKU-HYD-004","Antiseptic Solution 500ml",    "Pharma",         460, 18,  1_84_000, 100, "2025-03-01"),
        ("Hyderabad","SKU-HYD-005","Denim Jeans (Assorted Sizes)", "Apparel",        200, 95,  1_80_000, 40,  "2024-11-25"),  # red
        # Pune — ramp-up, high aging
        ("Pune",    "SKU-PUN-001", "Stainless Steel Water Bottle", "FMCG",           310, 65,  1_24_000, 75,  "2024-12-15"),  # red
        ("Pune",    "SKU-PUN-002", "Wireless Mouse",               "Electronics",    140, 42,  1_40_000, 30,  "2025-01-15"),  # amber
        ("Pune",    "SKU-PUN-003", "Bubble Wrap Roll 100m",        "Industrial",     85,  28,  42_000,   20,  "2025-02-20"),
        ("Pune",    "SKU-PUN-004", "Face Mask N95 (Box/50)",       "Pharma",         500, 55,  2_50_000, 100, "2025-01-10"),  # amber
        ("Pune",    "SKU-PUN-005", "Kurti Set Women (Assorted)",   "Apparel",        170, 78,  1_53_000, 40,  "2024-12-10"),  # red
    ]

    columns = [
        "branch_name", "sku_id", "sku_name", "category",
        "units_in_stock", "aging_days", "sales_q1_2025_inr",
        "reorder_threshold", "last_reorder_date"
    ]
    df = pd.DataFrame(data, columns=columns)

    # Derive aging zone
    def aging_zone(days):
        if days <= 30:
            return "Green"
        elif days <= 60:
            return "Amber"
        return "Red"

    df["aging_zone"] = df["aging_days"].apply(aging_zone)
    df["last_reorder_date"] = pd.to_datetime(df["last_reorder_date"])

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Branch_Inventory", index=False)

        # Summary sheet
        summary = df.groupby("branch_name").agg(
            total_skus=("sku_id", "count"),
            total_units=("units_in_stock", "sum"),
            avg_aging_days=("aging_days", "mean"),
            total_sales_inr=("sales_q1_2025_inr", "sum"),
            red_zone_count=("aging_zone", lambda x: (x == "Red").sum()),
            amber_zone_count=("aging_zone", lambda x: (x == "Amber").sum()),
        ).round(1).reset_index()
        summary.to_excel(writer, sheet_name="Branch_Summary", index=False)

        # Category breakdown
        cat_summary = df.groupby("category").agg(
            total_skus=("sku_id", "count"),
            total_units=("units_in_stock", "sum"),
            avg_aging_days=("aging_days", "mean"),
            total_sales_inr=("sales_q1_2025_inr", "sum"),
        ).round(1).reset_index()
        cat_summary.to_excel(writer, sheet_name="Category_Summary", index=False)

    print(f"  Created: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ensure_dir(DOCUMENTS_DIR)
    print("Generating NovaTrade Logistics knowledge base documents...\n")

    print("[1/5] Creating shipment_escalation_sop.pdf ...")
    create_sop_pdf()

    print("[2/5] Creating procurement_approval_policy.docx ...")
    create_procurement_policy_docx()

    print("[3/5] Creating inventory_management_process.docx ...")
    create_inventory_process_docx()

    print("[4/5] Creating q1_2025_ops_report.eml ...")
    create_ops_report_eml()

    print("[5/5] Creating branch_inventory_data.xlsx ...")
    create_inventory_xlsx()

    print("\nAll documents created successfully.")
    print(f"Location: {DOCUMENTS_DIR}")


if __name__ == "__main__":
    main()
