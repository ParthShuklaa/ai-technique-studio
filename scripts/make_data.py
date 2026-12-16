"""Generate the four use-case folders: documents, training data and evaluation set.

Run from the project root:  python scripts/make_data.py
Every use case follows the same shape, so you can copy one to add your own industry.
"""
import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1] / "usecases"

USECASES = {
    # ------------------------------------------------------------------ 1
    "invoice_compliance": {
        "title": "Invoice compliance",
        "industry": "Finance and procurement",
        "problem": "Accounts payable checks thousands of vendor invoices a month against contract C-2291. "
                   "Each check must return one rule code, and the answer must quote the contract.",
        "labels": ["RATE_ABOVE_CONTRACT", "LATE_INVOICE", "FREIGHT_NOT_ALLOWED", "DUPLICATE", "OK"],
        "few_shot_cues": {"freight": "FREIGHT_NOT_ALLOWED", "same po": "DUPLICATE"},
        "zero_shot_cues": {"freight": "Transport issue", "same po": "Possible duplicate",
                           "days after": "Late", "bills": "Overcharged"},
        "default_label": "OK",
        "generic_answer": "Invoices are usually checked against the agreed contract terms before payment.",
        "docs": {
            "contract_rates.md": "# Contract rates (C-2291)\nSteel pipes are priced at Rs 1,850 per metre. Copper wire is priced at Rs 420 per metre. "
                                 "Valves are priced at Rs 3,200 per unit. Cement bags are priced at Rs 390 per bag. Rates are fixed for the contract term.",
            "invoicing_rules.md": "# Invoicing rules\nThe vendor must raise every invoice within 30 days of delivery. Each invoice quotes the purchase order (PO) number and the vendor GSTIN.",
            "freight_policy.md": "# Freight and transport\nThe vendor pays all freight and transport costs. Freight charged on an invoice is not payable unless procurement agreed it in writing.",
            "duplicate_invoices.md": "# Duplicate invoices\nAn invoice with the same PO number and amount as an earlier invoice is put on hold and sent back to the vendor for clarification.",
            "payment_terms.md": "# Payment terms\nA valid invoice is paid within 45 days. Early payment within 10 days earns a 2% discount.",
        },
        "slots": {"item": [("steel pipes", "metre", "1,850", "1,950"), ("copper wire", "metre", "420", "480"),
                           ("valves", "unit", "3,200", "3,450"), ("cement bags", "bag", "390", "420")]},
        "patterns": {
            "RATE_ABOVE_CONTRACT": [
                ("Invoice INV-{n} bills {item} at Rs {hi} per {unit}. What is the contracted rate?", "{rate}", "contract_rates.md"),
                ("INV-{n}: vendor charged Rs {hi}/{unit} for {item}. What price did we agree in the contract?", "{rate}", "contract_rates.md"),
                ("The unit price on INV-{n} for {item} looks high at Rs {hi}. What should we be paying per {unit}?", "{rate}", "contract_rates.md"),
            ],
            "LATE_INVOICE": [
                ("Invoice INV-{n} was raised {late} days after delivery. What is the deadline for invoices?", "30 days", "invoicing_rules.md"),
                ("INV-{n} arrived {late} days after the goods were delivered. How long does the vendor have to invoice?", "30 days", "invoicing_rules.md"),
                ("Delivery was in March but INV-{n} came {late} days later. Is there a time limit for raising it?", "30 days", "invoicing_rules.md"),
            ],
            "FREIGHT_NOT_ALLOWED": [
                ("Invoice INV-{n} adds freight of Rs {fr}. Who pays for freight?", "vendor pays", "freight_policy.md"),
                ("INV-{n} includes a freight line of Rs {fr} for {item}. Is freight payable by us?", "vendor pays", "freight_policy.md"),
                ("There is a Rs {fr} transport charge on INV-{n}. Who covers transport costs?", "vendor pays", "freight_policy.md"),
            ],
            "DUPLICATE": [
                ("Invoice INV-{n} has the same PO and amount as INV-{m}. What do we do with it?", "on hold", "duplicate_invoices.md"),
                ("INV-{n} looks like INV-{m}: same PO number, same amount. How do we treat it?", "on hold", "duplicate_invoices.md"),
                ("We received INV-{n} and INV-{m} for one purchase order with identical totals. What is the process?", "on hold", "duplicate_invoices.md"),
            ],
            "OK": [
                ("Invoice INV-{n} for {item} matches the contract and was raised within {ok} days. When will it be paid?", "45 days", "payment_terms.md"),
                ("INV-{n} is correct on rate and timing. What are the payment terms?", "45 days", "payment_terms.md"),
                ("Everything on INV-{n} for {item} checks out. How soon do we pay a valid invoice?", "45 days", "payment_terms.md"),
            ],
        },
    },
    # ------------------------------------------------------------------ 2
    "hr_leave_policy": {
        "title": "HR leave policy assistant",
        "industry": "Human resources",
        "problem": "Employees ask the HR desk the same leave questions every day. Each question must be routed "
                   "to one leave category, and the answer must come from the current policy.",
        "labels": ["CASUAL_LEAVE", "SICK_LEAVE", "EARNED_LEAVE", "WORK_FROM_HOME"],
        "few_shot_cues": {"sick": "SICK_LEAVE", "from home": "WORK_FROM_HOME"},
        "zero_shot_cues": {"sick": "Medical", "home": "Remote work", "carry": "Annual leave", "casual": "Personal"},
        "default_label": "CASUAL_LEAVE",
        "generic_answer": "Leave rules vary by company; please check with your manager or HR.",
        "docs": {
            "casual_leave.md": "# Casual leave\nEmployees get 3 casual leave days per year. Casual leave cannot be carried forward and needs 1 day of notice.",
            "sick_leave.md": "# Sick leave\nEmployees get 5 sick leave days per year. A medical certificate is needed for more than 2 consecutive days.",
            "earned_leave.md": "# Earned leave\nEmployees earn 15 days of earned leave per year. Up to 10 unused days carry forward to the next year. Apply 7 days in advance.",
            "work_from_home.md": "# Work from home\nEmployees may work from home up to 2 days a week with manager approval. Work from home is not counted as leave.",
            "approvals.md": "# Approvals\nThe reporting manager approves all leave. Requests longer than 5 days also need HR approval.",
        },
        "slots": {"name": ["Asha", "Rohan", "Meera", "Karan", "Priya", "Vikram"]},
        "patterns": {
            "CASUAL_LEAVE": [
                ("{name} wants a casual leave day next Friday. How many casual days do we get a year?", "3 casual", "casual_leave.md"),
                ("How many casual leave days does {name} have in a year?", "3 casual", "casual_leave.md"),
                ("{name} needs a personal day for a family function. What is the yearly allowance for that type of leave?", "3 casual", "casual_leave.md"),
            ],
            "SICK_LEAVE": [
                ("{name} is sick for {d} days. Is a medical certificate needed?", "more than 2", "sick_leave.md"),
                ("If {name} takes {d} days of sick leave, what proof is required?", "more than 2", "sick_leave.md"),
                ("{name} had fever and missed {d} days of work. When do we ask for a doctor's note?", "more than 2", "sick_leave.md"),
            ],
            "EARNED_LEAVE": [
                ("{name} has {d} unused earned leave days. How many can carry forward?", "10 unused", "earned_leave.md"),
                ("Can {name} carry forward {d} days of earned leave to next year?", "10 unused", "earned_leave.md"),
                ("{name} did not use {d} of this year's annual days. What is the limit that rolls over?", "10 unused", "earned_leave.md"),
            ],
            "WORK_FROM_HOME": [
                ("{name} wants to work from home {d} days a week. What is allowed?", "2 days a week", "work_from_home.md"),
                ("How many days a week can {name} work from home?", "2 days a week", "work_from_home.md"),
                ("{name} asks to do remote working {d} days each week. What does the policy permit?", "2 days a week", "work_from_home.md"),
            ],
        },
    },
    # ------------------------------------------------------------------ 3
    "it_service_desk": {
        "title": "IT service desk triage",
        "industry": "IT operations",
        "problem": "The service desk receives hundreds of tickets a day. Each ticket needs the right priority code "
                   "and the first step from the knowledge base, so it reaches the right team fast.",
        "labels": ["P1_OUTAGE", "P2_SECURITY", "P3_ACCESS", "P4_HOW_TO"],
        "few_shot_cues": {"phishing": "P2_SECURITY", "down for": "P1_OUTAGE"},
        "zero_shot_cues": {"down": "Critical", "phish": "Security", "locked": "Login problem", "how do": "Question"},
        "default_label": "P4_HOW_TO",
        "generic_answer": "Please restart your device and raise a ticket if the problem continues.",
        "docs": {
            "kb_outage.md": "# KB-100 Major outage\nWhen a business system is down, not loading or cannot be opened by many users, whole offices or teams, it is a major outage. The service desk opens a major incident bridge within 15 minutes and updates the status page.",
            "kb_phishing.md": "# KB-200 Suspicious or phishing email\nAn email that claims to be from a known company or app and asks you to confirm a login, password or link on a strange site is phishing. Do not click links. Use the Report Phish button. The security team reviews every report.",
            "kb_access.md": "# KB-300 Locked account or forgotten password\nIf you are locked out, forgot your login or cannot sign in, unlock your account or reset your password yourself on the self-service password reset portal.",
            "kb_howto.md": "# KB-400 How-to: shared mailbox\nTo add or set up a shared mailbox or team inbox next to your own, follow the guide steps in article KB-404 in the knowledge base.",
            "sla.md": "# Service levels\nP1 response in 15 minutes, P2 in 1 hour, P3 in 4 hours, P4 in 1 working day.",
        },
        "slots": {"app": ["SAP", "the payroll portal", "Outlook", "the CRM", "Teams", "the expense tool"]},
        "patterns": {
            "P1_OUTAGE": [
                ("{app} is down for the whole Noida office. What happens first?", "15 minutes", "kb_outage.md"),
                ("Nobody in finance can open {app}; it has been down for 20 minutes. What is the process?", "15 minutes", "kb_outage.md"),
                ("Hundreds of users report {app} is not loading at all. How fast is the bridge opened?", "15 minutes", "kb_outage.md"),
            ],
            "P2_SECURITY": [
                ("I got a phishing email asking for my {app} password. What should I do?", "Report Phish", "kb_phishing.md"),
                ("Suspicious phishing link pretending to be {app}. How do I report it?", "Report Phish", "kb_phishing.md"),
                ("An email that claims to be from {app} wants me to confirm my login on a strange site. What now?", "Report Phish", "kb_phishing.md"),
            ],
            "P3_ACCESS": [
                ("My {app} account is locked after wrong passwords. How do I get back in?", "self-service password reset", "kb_access.md"),
                ("Locked out of {app}. Where do I reset my password?", "self-service password reset", "kb_access.md"),
                ("I forgot my login for {app} and can't sign in. How can I fix it myself?", "self-service password reset", "kb_access.md"),
            ],
            "P4_HOW_TO": [
                ("How do I add a shared mailbox in {app}?", "KB-404", "kb_howto.md"),
                ("Where can I find steps to add a shared mailbox for my team?", "KB-404", "kb_howto.md"),
                ("Can you guide me to set up a team inbox next to my own in {app}?", "KB-404", "kb_howto.md"),
            ],
        },
    },
    # ------------------------------------------------------------------ 4
    "contract_clause_risk": {
        "title": "Contract clause risk review",
        "industry": "Legal and risk",
        "problem": "The legal team reviews vendor contracts against the company playbook. Each clause gets one "
                   "risk code, and the reviewer needs the playbook position to push back.",
        "labels": ["LIABILITY_HIGH", "IP_HIGH", "RENEWAL_MEDIUM", "PAYMENT_LOW"],
        "few_shot_cues": {"liability": "LIABILITY_HIGH", "renew": "RENEWAL_MEDIUM"},
        "zero_shot_cues": {"liability": "Risky", "intellectual": "Ownership", "renew": "Renewal", "pay": "Commercial"},
        "default_label": "PAYMENT_LOW",
        "generic_answer": "This clause should be reviewed by the legal team before signing.",
        "docs": {
            "playbook_liability.md": "# Playbook: liability\nOur position: total liability is capped at 1x annual fees. Never accept unlimited liability, a removed cap, or responsibility for every loss with no ceiling.",
            "playbook_ip.md": "# Playbook: intellectual property\nOur position: the client owns all intellectual property in deliverables and work product, including reports and code the vendor creates. The vendor keeps only its pre-existing tools.",
            "playbook_renewal.md": "# Playbook: renewal\nOur position: no silent auto renew. If the term renews automatically or rolls over every year, either party may exit or cancel with 90 days notice.",
            "playbook_payment.md": "# Playbook: payment\nOur position: we pay invoices and settle bills within 60 days of receipt of a valid invoice; no interest on disputed amounts. Shorter pay terms such as 15 or 30 days are pushed back.",
        },
        "slots": {"vendor": ["Acme Cloud", "Nova Analytics", "Zen Logistics", "Orbit Software", "Delta Services"]},
        "patterns": {
            "LIABILITY_HIGH": [
                ("{vendor} clause: 'Customer liability shall be unlimited.' What is our playbook position?", "1x annual fees", "playbook_liability.md"),
                ("The {vendor} draft removes the liability cap entirely. What cap do we insist on?", "1x annual fees", "playbook_liability.md"),
                ("{vendor} wants us to be responsible for every loss with no ceiling. How do we respond?", "1x annual fees", "playbook_liability.md"),
            ],
            "IP_HIGH": [
                ("{vendor} clause: 'All intellectual property in deliverables stays with the vendor.' What do we require?", "client owns", "playbook_ip.md"),
                ("The {vendor} contract says the vendor owns the intellectual property it builds for us. Our stance?", "client owns", "playbook_ip.md"),
                ("{vendor} wants to keep the reports and code it creates for us. Who should own the work product?", "client owns", "playbook_ip.md"),
            ],
            "RENEWAL_MEDIUM": [
                ("{vendor} clause: 'The agreement will renew automatically each year.' What notice do we ask for?", "90 days", "playbook_renewal.md"),
                ("The {vendor} contract has auto renew with no exit. What is our standard?", "90 days", "playbook_renewal.md"),
                ("{vendor} wants the term to roll over every year unless cancelled a week before. What do we accept?", "90 days", "playbook_renewal.md"),
            ],
            "PAYMENT_LOW": [
                ("{vendor} clause: 'Payment is due within 30 days.' What payment term do we prefer?", "60 days", "playbook_payment.md"),
                ("The {vendor} draft asks us to pay invoices in 15 days. What is our usual pay term?", "60 days", "playbook_payment.md"),
                ("{vendor} expects settlement of bills quickly after receipt. How long do we normally take to pay?", "60 days", "playbook_payment.md"),
            ],
        },
    },
}


def fill(pattern, uc, rnd):
    v = {"n": rnd.randint(1000, 9999), "m": rnd.randint(1000, 9999), "late": rnd.randint(31, 80),
         "ok": rnd.randint(2, 28), "fr": rnd.choice(["4,500", "8,000", "12,000"]), "d": rnd.randint(3, 14)}
    for key, values in uc["slots"].items():
        choice = rnd.choice(values)
        if key == "item":
            v.update(item=choice[0], unit=choice[1], rate=choice[2], hi=choice[3])
        else:
            v[key] = choice
    q, fact, src = pattern
    q = q.format(**v)
    return q[0].upper() + q[1:], fact.format(**v), src


def build(name, uc):
    folder = ROOT / name
    (folder / "docs").mkdir(parents=True, exist_ok=True)
    for fname, text in uc["docs"].items():
        (folder / "docs" / fname).write_text(text + "\n", encoding="utf-8")

    config = {k: uc[k] for k in ["title", "industry", "problem", "labels", "few_shot_cues",
                                 "zero_shot_cues", "default_label", "generic_answer"]}
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")

    rnd = random.Random(42)
    train, evals = [], []
    for label, patterns in uc["patterns"].items():
        for _ in range(50):                                   # 50 training rows per label, from 2 phrasings
            q, fact, src = fill(patterns[rnd.randint(0, 1)], uc, rnd)
            train.append({"question": q, "label": label})
        for idx in [0, 1, 2, 2, 2]:                           # 5 eval rows per label; phrasing 3 is unseen in training
            q, fact, src = fill(patterns[idx], uc, rnd)
            evals.append({"question": q, "label": label, "fact": fact, "source": src})
    rnd.shuffle(train)
    with open(folder / "train.jsonl", "w", encoding="utf-8") as f:
        for row in train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(folder / "eval.jsonl", "w", encoding="utf-8") as f:
        for row in evals:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{name:24} docs={len(uc['docs'])} train={len(train)} eval={len(evals)}")


if __name__ == "__main__":
    for name, uc in USECASES.items():
        build(name, uc)
