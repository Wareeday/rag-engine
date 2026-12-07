"""Generate realistic sample PDFs (tables, running headers/footers, multi-page) for 2 tenants.
Usage: python scripts/make_sample_pdfs.py"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent.parent / "samples"
OUT.mkdir(exist_ok=True)
S = getSampleStyleSheet()
P = lambda t, st="Normal": Paragraph(t, S[st])  # noqa: E731


def grid(rows, widths=None):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    return t


def build(name, story, header=None, pages=None):
    def deco(canvas, doc):
        canvas.setFont("Helvetica", 8)
        if header:
            canvas.drawString(72, 760, header)
        if pages:
            canvas.drawRightString(540, 30, f"Page {doc.page} of {pages}")
    SimpleDocTemplate(str(OUT / name), pagesize=letter).build(story, onFirstPage=deco, onLaterPages=deco)
    print("wrote", OUT / name)


# ----------------------------------------------------------------- Tenant A: invoice + claim
build("A_invoice_northwind.pdf", [
    P("INVOICE", "Title"), P("<b>Northwind Medical Supplies</b><br/>400 Harbor Way, Portland, OR 97201"),
    Spacer(1, 10),
    P("Invoice Number: INV-2026-0412<br/>Invoice Date: March 3, 2026<br/>Due Date: April 2, 2026<br/>"
      "Payment Terms: Net 30<br/>Currency: USD"),
    Spacer(1, 6), P("<b>Bill To:</b> Acme Health Partners, 88 Market Street, Seattle, WA 98101"), Spacer(1, 12),
    grid([["Description", "Qty", "Unit Price", "Amount"],
          ["Surgical gloves (box of 100)", "20", "12.50", "250.00"],
          ["Digital thermometer", "10", "18.00", "180.00"],
          ["Wound dressing kit", "15", "24.00", "360.00"]], [240, 50, 80, 80]),
    Spacer(1, 10), P("Subtotal: 790.00<br/>Sales tax (8%): 63.20<br/><b>Total Amount Due: 853.20 USD</b>"),
    Spacer(1, 10), P("Please remit payment by bank transfer to account 00123456, referencing the invoice number."),
])

build("A_claim_CLM-77821.pdf", [
    P("Claim Summary", "Heading1"),
    P("Claim Number: CLM-77821<br/>Policy Number: PX-4402981<br/>Claimant: Jordan Ellis<br/>"
      "Date of Service: 2026-01-14<br/>Date Filed: 2026-01-20<br/>Claim Type: Medical - Outpatient<br/>"
      "Provider: Lakeside Orthopedic Clinic"),
    Spacer(1, 8),
    P("Diagnosis codes: M25.511 (pain in right shoulder), S43.401A (unspecified sprain of right shoulder joint)."),
    P("The claimant presented with right shoulder pain following a fall. The insured is enrolled in the Gold PPO plan."),
    PageBreak(),
    P("Service Lines", "Heading1"),
    grid([["CPT", "Description", "Units", "Billed", "Allowed"],
          ["73030", "X-ray shoulder, 2+ views", "1", "220.00", "180.50"],
          ["99204", "New patient office visit", "1", "480.00", "410.00"],
          ["29826", "Arthroscopic decompression", "1", "2,350.00", "1,900.00"],
          ["97110", "Therapeutic exercise", "15", "1,200.00", "490.00"]], [50, 190, 50, 80, 80]),
    Spacer(1, 8), P("Total billed: 4,250.00. Total allowed: 2,980.50."),
    PageBreak(),
    P("Determination", "Heading1"),
    P("Claim Status: Partially approved. Amount Approved: 2,980.50 USD out of 4,250.00 USD billed."),
    P("Reason for reduction: Physical therapy (CPT 97110) exceeds the plan limit of 12 visits per calendar year; "
      "units beyond the limit were not allowed."),
    P("The claimant may file an appeal within 180 days of this determination by writing to the Appeals Department."),
], header="Confidential - Acme Health Claims Department", pages=3)

# ----------------------------------------------------------------- Tenant B: RFP + compliance policy
build("B_rfp_riverton_portal.pdf", [
    P("Request for Proposal", "Title"),
    P("Issuing Organization: City of Riverton, Department of Technology<br/>"
      "Title: Citizen Services Portal Modernization<br/>RFP Number: RFP-2026-017<br/>"
      "Issue Date: February 2, 2026<br/>Deadline for Vendor Questions: February 20, 2026<br/>"
      "Proposal Submission Deadline: March 18, 2026 at 5:00 PM Pacific<br/>"
      "Procurement Contact: procurement@riverton.example"),
    PageBreak(),
    P("Scope of Work", "Heading1"),
    P("The City seeks a vendor to replace its legacy permit and utility-billing portal with a modern, "
      "mobile-friendly citizen services platform, including data migration and five years of support."),
    P("Mandatory Requirements", "Heading2"),
    P("1. Vendor must provide a current SOC 2 Type II report.<br/>2. The solution must meet WCAG 2.1 AA accessibility.<br/>"
      "3. All citizen data must reside in the United States."),
    PageBreak(),
    P("Evaluation and Budget", "Heading1"),
    grid([["Criterion", "Weight"], ["Technical approach", "40%"], ["Cost", "30%"],
          ["Relevant experience", "20%"], ["References", "10%"]], [200, 80]),
    Spacer(1, 8), P("The total contract value shall not exceed $1,200,000 over five years."),
    P("Required certifications: SOC 2 Type II and ISO 27001."),
], header="City of Riverton - RFP-2026-017 - Confidential", pages=3)

build("B_policy_data_retention.pdf", [
    P("Data Retention and Breach Notification Policy", "Title"),
    P("Purpose and scope. This policy implements GDPR and CCPA requirements for Globex Corp and applies to all "
      "employees and processors handling personal data of individuals in the European Union and California."),
    P("Effective date: July 1, 2026. Policy owner: Chief Compliance Officer."),
    PageBreak(),
    P("Obligations", "Heading1"),
    P("Globex shall notify the supervisory authority within 72 hours of becoming aware of a personal data breach. "
      "Customer records must be retained for 7 years and then securely deleted. Personal data must be encrypted at "
      "rest using AES-256 and in transit using TLS 1.2 or higher."),
    P("Employees are prohibited from storing personal data on unmanaged personal devices."),
    PageBreak(),
    P("Penalties and Review", "Heading1"),
    P("Non-compliance may result in fines of up to 4% of annual global turnover. This policy is reviewed annually "
      "by the compliance committee."),
], header="Globex Corp - Internal Compliance Policy", pages=3)
