"""Synthetic evaluation dataset — 20 classification examples.

These examples are **synthetic and made up** for this demo. They imitate
the shape of short member-report snippets (billing, eligibility, claims,
provider) but contain no real member data, no real member IDs, and no
real dates. They exist only to exercise the pipeline and the evaluation
harness with measurable, reproducible numbers.
"""

from __future__ import annotations

from prompt_pipeline.evaluator import EvalExample

LABELS = ("billing", "eligibility", "claims", "provider")

SYNTHETIC_EXAMPLES: list[EvalExample] = [
    EvalExample(
        text="Member called about an invoice: the monthly premium payment was charged twice.",
        expected="billing",
    ),
    EvalExample(
        text="Please check whether this member is eligible for coverage starting next month.",
        expected="eligibility",
    ),
    EvalExample(
        text="The claim for the March visit was denied and the member wants to file an appeal.",
        expected="claims",
    ),
    EvalExample(
        text="Member needs an appointment with a doctor at the clinic near her home.",
        expected="provider",
    ),
    EvalExample(
        text="The bill shows a balance due of $45 even though the payment was already sent.",
        expected="billing",
    ),
    EvalExample(
        text="Enrollment is complete but eligibility for the new plan is still pending.",
        expected="eligibility",
    ),
    EvalExample(
        text="Requesting reimbursement for a claim submitted last week for lab work.",
        expected="claims",
    ),
    EvalExample(
        text="The hospital asked us to confirm the physician referral before the visit.",
        expected="provider",
    ),
    EvalExample(
        text="Member was charged a late fee on the premium invoice by mistake.",
        expected="billing",
    ),
    EvalExample(
        text="Does this member qualify for coverage under the new eligibility rules?",
        expected="eligibility",
    ),
    EvalExample(
        text="The claim status page shows the claim was received but not yet processed.",
        expected="claims",
    ),
    EvalExample(
        text="Member wants to change her primary care doctor and book an appointment.",
        expected="provider",
    ),
    EvalExample(
        text="The payment portal shows the invoice as unpaid although the bank confirms the payment.",
        expected="billing",
    ),
    EvalExample(
        text="Coverage start date depends on when enrollment and eligibility are confirmed.",
        expected="eligibility",
    ),
    EvalExample(
        text="Member submitted a claim for the emergency room visit and is waiting on reimbursement.",
        expected="claims",
    ),
    EvalExample(
        text="The clinic called to reschedule the appointment with the physician.",
        expected="provider",
    ),
    EvalExample(
        text="Why was the premium bill higher this month? The member wants an itemised invoice.",
        expected="billing",
    ),
    EvalExample(
        text="New hire onboarding: verify eligibility before the coverage start date.",
        expected="eligibility",
    ),
    EvalExample(
        text="The appeal for the denied claim needs the original claim number attached.",
        expected="claims",
    ),
    EvalExample(
        text="Member asked for the hospital address and the doctor's office hours.",
        expected="provider",
    ),
]
