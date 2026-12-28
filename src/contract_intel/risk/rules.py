"""The risk catalogue. Adding a rule is one more entry here, nothing else.

Two kinds of rule:

* ``PresenceRule``: a clause that is risky when it appears. The model reads the best-matching
  passages, and its flag only counts if it quotes real contract text containing the trigger.
* ``AbsenceRule``: a protection that should be there. Whether something is missing is decided
  by scanning the whole contract for marker phrases, not by a model: a model cannot reliably
  prove that something does not exist.
"""

import re
from dataclasses import dataclass

from contract_intel.db.models import Severity


@dataclass(frozen=True)
class PresenceRule:
    name: str
    label: str
    severity: Severity
    criteria: str  # what counts as risky, shown to the model
    query: str  # what we search the contract for
    trigger: re.Pattern[str]  # words the supporting quote must contain
    # Wording that is risky on its own. A match is flagged without asking the model, because a
    # small model misses plain cases. Only for patterns that are rarely innocent.
    detector: re.Pattern[str] | None = None
    # Wording that shows a quote is not the risk (for example a mutual termination right).
    exclude: re.Pattern[str] | None = None


@dataclass(frozen=True)
class AbsenceRule:
    name: str
    label: str
    severity: Severity
    explanation: str  # shown when the clause is missing
    markers: re.Pattern[str]  # phrases that show the clause is present


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.DOTALL)


# More than 60 days, as digits or words ("90", "ninety (90)", "one hundred twenty").
_LATE_DAYS = (
    r"(?:(?:sixty-one|seventy|eighty|ninety|one hundred|\w+ hundred)[\w -]{0,20}?\s*)?"
    r"\(?(?:6[1-9]|[7-9]\d|\d{3,})\)?\s*(?:calendar |business )?days"
    r"|(?:seventy|eighty|ninety|one hundred)[\w -]{0,20}?\s*(?:calendar |business )?days"
)

PRESENCE_RULES: tuple[PresenceRule, ...] = (
    PresenceRule(
        "one_sided_termination",
        "One-sided termination rights",
        Severity.HIGH,
        "The parties have clearly different termination rights: one party may terminate "
        "for convenience and the other may not, or the notice periods differ a lot. Quote the "
        "passage for each side, joined with ' ... '. Say which party is disadvantaged.",
        "terminate termination notice days written notice for convenience",
        _rx(r"terminat"),
        exclude=_rx(r"\b(?:either|each|both) part(?:y|ies)\b|\bmutual"),
    ),
    PresenceRule(
        "auto_renewal",
        "Automatic renewal",
        Severity.MEDIUM,
        "The agreement renews or extends by itself unless a party gives notice, especially if "
        "the notice window is short or easy to miss.",
        "automatically renew renewal term extended unless notice non-renewal",
        _rx(r"renew|extend"),
    ),
    PresenceRule(
        "broad_indemnity",
        "Broad indemnification",
        Severity.HIGH,
        "One party must indemnify or hold the other harmless broadly or without limit, for "
        "example for any claims or losses, including ones the other party caused.",
        "indemnify hold harmless defend claims losses damages indemnification",
        _rx(r"indemn|hold harmless"),
        detector=_rx(
            r"indemnif\w*[^.]{0,120}\bany and all\b|\bany and all\b[^.]{0,160}indemnif"
            r"|indemnif\w*[^.]{0,200}(?:whether or not|including (?:those )?(?:arising|caused)"
            r"[^.]{0,40}(?:own|its) (?:negligence|fault|acts))"
        ),
    ),
    PresenceRule(
        "unilateral_change",
        "Unilateral changes",
        Severity.MEDIUM,
        "One party may change the terms, scope, prices or the agreement itself without the "
        "other party's agreement, or has sole discretion over an important decision.",
        "may modify amend change terms unilaterally sole discretion without consent",
        _rx(r"modif|amend|chang|sole discretion|unilateral|at any time"),
        detector=_rx(
            r"\b(?:may|reserves? the right to|shall have the right to)\s+"
            r"(?:modify|change|amend|revise|update|vary)\b[^.]{0,120}"
            r"(?:at any time|sole discretion|without (?:notice|consent|prior)|by posting"
            r"|unilateral)"
            r"|\bunilateral(?:ly)?\s+(?:modify|change|amend|revise|vary)"
        ),
    ),
    PresenceRule(
        "restrictive_covenant",
        "Exclusivity or non-compete",
        Severity.MEDIUM,
        "One party is restricted from working with others, must deal exclusively with the other "
        "party, or may not compete or solicit staff or customers.",
        "exclusive exclusivity non-compete not compete solicit restrict other clients",
        _rx(r"exclusiv|compet|solicit|restrict"),
    ),
    PresenceRule(
        "payment_risk",
        "Risky payment terms",
        Severity.MEDIUM,
        "Payment is due very late (more than 60 days), depends on something outside the "
        "payee's control such as the payer being paid first, or may be withheld or reduced at "
        "the payer's discretion.",
        "payment due within days of invoice pay withhold contingent upon receipt of funds",
        _rx(r"pay|invoice|fee"),
        detector=_rx(
            r"pa(?:y|id|yment)[^.]{0,100}\b(?:within|after|net)\s+"
            + _LATE_DAYS
            + r"|\bnet\s+(?:6[1-9]|[7-9]\d|\d{3,})\b"
            r"|pay[- ]when[- ]paid|pay[- ]if[- ]paid"
            r"|(?:after|when|once|until)\s+(?:the\s+\w+\s+)?(?:receives?|received)\s+payment"
            r"\s+from\s+(?:its|the|their)\s+(?:client|customer)"
            r"|no obligation to pay[^.]{0,60}(?:client|customer)"
            r"|(?:payment|pay)[^.]{0,80}(?:conditional|contingent|dependent)\s+(?:up)?on\s+"
            r"[^.]{0,60}(?:receiv|paid|payment from)"
            r"|\bonly (?:after|when|once|if)\b[^.]{0,60}\b(?:client|customer|owner)\b[^.]{0,40}"
            r"\b(?:pays|paid|payment|receives)\b"
        ),
    ),
)

ABSENCE_RULES: tuple[AbsenceRule, ...] = (
    AbsenceRule(
        "liability_cap_missing",
        "No limitation of liability",
        Severity.HIGH,
        "No clause limiting a party's liability was found, so liability may be unlimited.",
        _rx(
            r"limitation of liability|limit(?:s|ation)? (?:of|on) (?:its |the |each party's )?"
            r"liability|aggregate liability|total liability|maximum liability|cap on liability"
            r"|liab\w+[^.]{0,120}(?:shall|will) not exceed"
        ),
    ),
    AbsenceRule(
        "confidentiality_missing",
        "No confidentiality clause",
        Severity.MEDIUM,
        "No confidentiality or non-disclosure clause was found.",
        _rx(r"\bconfidential|\bnon-?disclosure|\bproprietary information"),
    ),
    AbsenceRule(
        "governing_law_missing",
        "No governing law",
        Severity.MEDIUM,
        "No governing-law clause was found, so it is unclear which jurisdiction's law applies.",
        # Not the bare phrase "laws of the": it also appears in perjury and compliance wording.
        _rx(
            r"governing law|governed by|governed and construed|"
            r"construed (?:in accordance )?(?:with|under)|shall be governed|subject to the laws"
        ),
    ),
    AbsenceRule(
        "dispute_resolution_missing",
        "No dispute resolution",
        Severity.LOW,
        "No arbitration, mediation, venue or jurisdiction clause was found for disputes.",
        # Not the bare words "jurisdiction" or "forum": they appear in unrelated clauses.
        _rx(
            r"\barbitrat|\bmediat|\bdispute resolution|\bvenue\b|\bforum selection|"
            r"\bexclusive jurisdiction|\bsubmit to the jurisdiction|\bjurisdiction of the courts|"
            r"\bcourts? of |\bcourts? (?:located|sitting) in|"
            # "any action shall be brought in ...", "any lawsuit shall be filed in ...": a venue
            # clause, but only when a legal proceeding is named ("a report filed in" is not one).
            r"(?:action|suit|proceedings?|claims?|disputes?)[^.]{0,80}"
            r"\b(?:brought|filed|commenced|instituted)\s+(?:only |exclusively )?(?:in|before)\b"
        ),
    ),
    AbsenceRule(
        "ip_ownership_missing",
        "No intellectual property terms",
        Severity.MEDIUM,
        "No clause on who owns the work product or intellectual property was found.",
        _rx(
            r"\bintellectual property|\bwork products?\b|\bwork made for hire|\bcopyright|"
            r"\bpatent|\bownership"
        ),
    ),
)

_ALL: tuple[AbsenceRule | PresenceRule, ...] = (*ABSENCE_RULES, *PRESENCE_RULES)
ALL_RULE_NAMES: tuple[str, ...] = tuple(rule.name for rule in _ALL)
RULE_LABELS: dict[str, str] = {rule.name: rule.label for rule in _ALL}
RULE_SEVERITY: dict[str, Severity] = {rule.name: rule.severity for rule in _ALL}
