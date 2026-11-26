"""Generate a synthetic, labelled customer-support dataset.

Real projects would export historical tickets from the helpdesk (Zendesk,
Freshdesk, ServiceNow...) with the agent-assigned category as the label.
This script produces a deterministic stand-in so the pipeline runs end to end.

The templates deliberately include noise (typos, mixed intents, varying
length) so the baseline is not trivially perfect. A *hand-written* holdout set
(data/tickets_holdout.csv) is kept separate and is what evaluation reports.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

SEED = 42
PER_CLASS = 120
OUT = Path(__file__).resolve().parent.parent / "data" / "tickets.csv"

TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "I was charged {amount} twice this month, please refund one of them",
        "Why is my invoice for {month} higher than usual?",
        "Can you send me a copy of my last invoice? I need it for {reason}",
        "My credit card was declined but I still see a pending charge of {amount}",
        "How do I change the payment method on my {plan} subscription?",
        "I cancelled my {plan} plan but you still billed me {amount}",
        "Please update the billing address and VAT number on my account",
        "I want a refund for the {plan} upgrade, I clicked it by mistake",
        "There is a charge of {amount} on my statement I don't recognise",
        "do you offer annual billing discount for the {plan} tier?",
        "invoice {invoice} shows wrong company name, pls fix",
        "the promo code {promo} was not applied to my payment",
    ],
    "technical_issue": [
        "The {feature} page keeps crashing with error {code}",
        "App is very slow since the last update, {feature} takes forever to load",
        "I get a {code} error when I call the API endpoint /v1/{endpoint}",
        "Sync between mobile and desktop stopped working for {feature}",
        "Export to CSV produces an empty file",
        "The webhook is not firing when a new {entity} is created",
        "{feature} shows a blank white screen on {browser}",
        "Uploads fail with timeout for files bigger than {size}",
        "notifications are not being delivered since {month}",
        "integration with {integration} broke, getting {code} every time",
        "the dashboard charts are not rendering, console says {code}",
        "search returns no results even though the {entity} exists",
    ],
    "account_access": [
        "I can't log in, it says my password is incorrect but I just reset it",
        "I am not receiving the 2FA code on my phone",
        "My account got locked after too many attempts, please unlock",
        "How do I reset my password? The reset email never arrives",
        "SSO login with {idp} redirects me back to the login page",
        "I need to transfer account ownership to my colleague",
        "Please delete my account and all associated data",
        "I lost access to the email address linked to my account",
        "how can I add a new admin user to our workspace",
        "login link expired immediately, cannot get into my account",
        "I changed my phone and the authenticator app no longer works",
        "my teammate was removed by mistake, how do we restore their access",
    ],
    "general_inquiry": [
        "Do you have a {plan} plan for non-profits?",
        "What are your support hours on weekends?",
        "Is there a mobile app for {browser}?",
        "Where can I find documentation about {feature}?",
        "Do you integrate with {integration}?",
        "Can I schedule a demo for my team next week?",
        "What is your data retention policy?",
        "Are you GDPR compliant and where is data hosted?",
        "do you have a roadmap for {feature}?",
        "I'd like to give some feedback about the new design",
        "Is there a partner or reseller program?",
        "How many users are included in the {plan} plan?",
    ],
}

SLOTS: dict[str, list[str]] = {
    "amount": ["$49", "$120", "EUR 30", "$9.99", "$1,200"],
    "month": ["January", "March", "last month", "October"],
    "reason": ["accounting", "my tax return", "an audit", "reimbursement"],
    "plan": ["Pro", "Business", "Enterprise", "Starter"],
    "invoice": ["INV-2231", "INV-9902", "#55120"],
    "promo": ["SPRING20", "WELCOME10", "BF2025"],
    "feature": ["reports", "calendar", "billing history", "analytics", "file viewer"],
    "code": ["500", "403", "ERR_CONN_RESET", "TypeError: undefined", "504"],
    "endpoint": ["orders", "users", "events", "invoices"],
    "entity": ["contact", "order", "ticket", "project"],
    "browser": ["Safari", "Chrome", "Firefox", "Android", "iPad"],
    "size": ["10MB", "50MB", "1GB"],
    "integration": ["Slack", "Salesforce", "Jira", "HubSpot"],
    "idp": ["Okta", "Azure AD", "Google Workspace"],
}

PREFIXES = ["", "", "", "Hi, ", "Hello team, ", "URGENT: ", "hey, ", "Good morning. "]
SUFFIXES = ["", "", "", " Thanks.", " Please help asap!", " Regards, Sam", " thx"]


def _fill(template: str, rng: random.Random) -> str:
    out = template
    for key, values in SLOTS.items():
        token = "{" + key + "}"
        while token in out:
            out = out.replace(token, rng.choice(values), 1)
    return out


def _typo(text: str, rng: random.Random) -> str:
    """Swap two adjacent characters ~20% of the time to simulate real noise."""
    if len(text) < 10 or rng.random() > 0.2:
        return text
    i = rng.randrange(1, len(text) - 2)
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def generate(seed: int = SEED, per_class: int = PER_CLASS) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[str, str]] = []
    for label, templates in TEMPLATES.items():
        for _ in range(per_class):
            body = _fill(rng.choice(templates), rng)
            text = _typo(rng.choice(PREFIXES) + body + rng.choice(SUFFIXES), rng)
            rows.append((text, label))
    rng.shuffle(rows)
    return rows


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text", "label"])
        writer.writerows(generate())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
