"""Built-in extraction schemas + a keyword classifier. Users can also pass a custom schema
in the same format: {"name": "...", "fields": [{"name","type","description","item_fields"?}]}.
Field types: string | number | integer | boolean | date | list[string] | list[object]."""
import re

F = lambda name, type_, desc, **kw: {"name": name, "type": type_, "description": desc, **kw}  # noqa: E731

SCHEMAS: dict[str, dict] = {
    "invoice": {
        "description": "Vendor invoice / bill",
        "keywords": ["invoice", "bill to", "amount due", "subtotal", "invoice number", "remit", "balance due"],
        "fields": [
            F("invoice_number", "string", "Invoice number / ID"),
            F("invoice_date", "date", "Invoice issue date (ISO YYYY-MM-DD)"),
            F("due_date", "date", "Payment due date (ISO YYYY-MM-DD)"),
            F("vendor_name", "string", "Name of the company issuing the invoice"),
            F("bill_to", "string", "Customer / company being billed"),
            F("currency", "string", "3-letter ISO currency code, e.g. USD"),
            F("subtotal", "number", "Subtotal before tax"),
            F("tax_amount", "number", "Total tax amount"),
            F("total_amount", "number", "Total amount due"),
            F("payment_terms", "string", "Payment terms, e.g. Net 30"),
            F("line_items", "list[object]", "Invoice line items",
              item_fields=[F("description", "string", ""), F("quantity", "number", ""),
                           F("unit_price", "number", ""), F("amount", "number", "")]),
        ],
    },
    "insurance_claim": {
        "description": "Insurance / healthcare claim",
        "keywords": ["claim number", "policy number", "claimant", "date of loss", "insured", "diagnosis",
                     "explanation of benefits", "adjuster", "member id", "claim status"],
        "fields": [
            F("claim_number", "string", "Claim number / ID"),
            F("policy_number", "string", "Policy or member number"),
            F("claimant_name", "string", "Name of claimant / patient / insured"),
            F("date_of_loss", "date", "Date of loss or service (ISO YYYY-MM-DD)"),
            F("date_filed", "date", "Date the claim was filed (ISO YYYY-MM-DD)"),
            F("claim_type", "string", "Type of claim (medical, auto, property, ...)"),
            F("provider_name", "string", "Provider / facility / repair shop"),
            F("diagnosis_codes", "list[string]", "ICD-10 or similar diagnosis codes"),
            F("procedure_codes", "list[string]", "CPT/HCPCS or similar procedure codes"),
            F("amount_billed", "number", "Total amount billed / claimed"),
            F("amount_approved", "number", "Amount approved / allowed / paid"),
            F("claim_status", "string", "Status: approved, denied, pending, ..."),
            F("denial_reason", "string", "Reason for denial or reduction, if any"),
        ],
    },
    "rfp": {
        "description": "Request for Proposal / security questionnaire",
        "keywords": ["request for proposal", "rfp", "bidder", "proposal", "submission deadline",
                     "evaluation criteria", "scope of work", "vendor shall", "respondent"],
        "fields": [
            F("issuing_organization", "string", "Organization issuing the RFP"),
            F("rfp_title", "string", "Title of the RFP"),
            F("rfp_number", "string", "RFP reference number"),
            F("issue_date", "date", "Issue date (ISO YYYY-MM-DD)"),
            F("questions_deadline", "date", "Deadline for vendor questions (ISO YYYY-MM-DD)"),
            F("submission_deadline", "date", "Proposal submission deadline (ISO YYYY-MM-DD)"),
            F("contact_email", "string", "Procurement contact email"),
            F("estimated_budget", "string", "Budget or contract value, as written"),
            F("scope_summary", "string", "One or two sentence summary of the scope of work"),
            F("mandatory_requirements", "list[string]", "Mandatory / must-have requirements"),
            F("evaluation_criteria", "list[string]", "Evaluation / scoring criteria, with weights if given"),
            F("required_certifications", "list[string]", "Required certifications or compliance standards"),
        ],
    },
    "compliance": {
        "description": "Compliance policy / regulation",
        "keywords": ["compliance", "regulation", "shall comply", "regulatory", "audit", "obligation",
                     "gdpr", "hipaa", "sox", "penalt", "policy", "prohibited"],
        "fields": [
            F("document_title", "string", "Title of the policy / regulation"),
            F("framework_or_regulator", "string", "Regulator or framework (GDPR, HIPAA, SOC 2, ...)"),
            F("effective_date", "date", "Effective date (ISO YYYY-MM-DD)"),
            F("jurisdiction", "string", "Jurisdiction / geography it applies to"),
            F("responsible_party", "string", "Role or team responsible for compliance"),
            F("key_obligations", "list[string]", "Key obligations (things that MUST be done)"),
            F("prohibited_activities", "list[string]", "Prohibited activities"),
            F("reporting_deadlines", "list[string]", "Reporting / notification deadlines"),
            F("penalties", "string", "Penalties for non-compliance"),
            F("review_frequency", "string", "How often the policy is reviewed"),
        ],
    },
    "generic": {
        "description": "Any other document",
        "keywords": [],
        "fields": [
            F("document_title", "string", "Title of the document"),
            F("document_date", "date", "Main date of the document (ISO YYYY-MM-DD)"),
            F("parties", "list[string]", "People / organizations involved"),
            F("summary", "string", "Two sentence summary"),
            F("key_figures", "list[string]", "Important numbers, amounts or deadlines, with their labels"),
        ],
    },
}


def classify(text: str) -> str:
    """Cheap keyword classifier over the first ~6000 chars. Returns a SCHEMAS key."""
    t = text[:6000].lower()
    best, best_score = "generic", 0
    for name, spec in SCHEMAS.items():
        score = sum(len(re.findall(re.escape(k), t)) for k in spec["keywords"])
        if score > best_score:
            best, best_score = name, score
    return best if best_score >= 2 else "generic"


def public_catalog() -> list[dict]:
    return [{"name": n, "description": s["description"], "fields": s["fields"]} for n, s in SCHEMAS.items()]
