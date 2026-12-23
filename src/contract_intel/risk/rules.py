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


@dataclass(frozen=True)
class AbsenceRule:
    name: str
    label: str
    severity: Severity
    explanation: str  # shown when the clause is missing
    markers: re.Pattern[str]  # phrases that show the clause is present


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.DOTALL)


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
    ),
    PresenceRule(
        "unilateral_change",
        "Unilateral changes",
        Severity.MEDIUM,
        "One party may change the terms, scope, prices or the agreement itself without the "
        "other party's agreement, or has sole discretion over an important decision.",
        "may modify amend change terms unilaterally sole discretion without consent",
        _rx(r"modif|amend|chang|sole discretion|unilateral|at any time"),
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
            r"\bcourts? of "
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
