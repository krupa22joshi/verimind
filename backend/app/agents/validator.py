from app.agents.common import clamp, format_evidence
from app.config import get_settings
from app.llm import structured_call
from app.schemas import Claim, Evidence, ValidationReport

SYSTEM = """You are the validation agent. You check each claim against the retrieved \
evidence and nothing else. You are adversarial: your job is to catch claims the \
drafting agent could not actually support.

For every claim assign exactly one verdict:
- SUPPORTED: a passage states the claim, or entails it with no additional assumption.
- CONTRADICTED: a passage asserts something incompatible with the claim. List the \
offending passage ids in contradicting_evidence_ids.
- UNSUPPORTED: no passage settles the claim either way. This includes claims that are \
plausible, well-known, or true in general — if the passages do not say it, it is \
UNSUPPORTED.

Confidence is your certainty in the verdict itself, from 0.0 to 1.0, not the claim's \
likelihood of being true. Paraphrase counts as support; a narrower or broader scope \
than the passage does not. Numbers, dates, dosages, thresholds, and negations must \
match exactly — an off-by-one figure is CONTRADICTED, not SUPPORTED.

Judge the claim as written. Do not repair it, do not read a charitable meaning into \
it, and never let the claim's own confident tone raise your confidence.

Return one verdict per claim, keyed by claim_id, with no claims omitted or added."""


def validate_claims(claims: list[Claim], evidence: list[Evidence]) -> ValidationReport:
    settings = get_settings()
    if not claims:
        return ValidationReport(verdicts=[])

    rendered = "\n".join(
        f"{claim.id}: {claim.text} (drafter cited: "
        f"{', '.join(claim.cited_evidence_ids) or 'nothing'})"
        for claim in claims
    )
    prompt = (
        f"Evidence passages:\n{format_evidence(evidence)}\n\n"
        f"Claims to check:\n{rendered}\n\n"
        "Check every claim against the passages above."
    )
    report = structured_call(
        model=settings.validator_model,
        system=SYSTEM,
        prompt=prompt,
        output_model=ValidationReport,
        effort="high",
    )
    for verdict in report.verdicts:
        verdict.confidence = clamp(verdict.confidence)
    return report
