import pytest

from contract_intel.risk.rules import (
    ABSENCE_RULES,
    ALL_RULE_NAMES,
    PRESENCE_RULES,
    RULE_LABELS,
    RULE_SEVERITY,
)


def test_rule_names_are_unique_and_lower_case() -> None:
    assert len(set(ALL_RULE_NAMES)) == len(ALL_RULE_NAMES)
    assert all(name == name.lower() and name.isascii() for name in ALL_RULE_NAMES)
    assert set(RULE_LABELS) == set(ALL_RULE_NAMES) == set(RULE_SEVERITY)


@pytest.mark.parametrize("rule", PRESENCE_RULES, ids=lambda r: r.name)
def test_presence_rules_are_complete(rule) -> None:  # type: ignore[no-untyped-def]
    assert rule.criteria.strip() and rule.query.strip() and rule.label.strip()


@pytest.mark.parametrize(
    ("rule_name", "text", "present"),
    [
        ("liability_cap_missing", "Insurance. Liability Insurance coverage of $1,000,000.", False),
        ("liability_cap_missing", "10. LIMITATION OF LIABILITY. Neither party is liable...", True),
        ("liability_cap_missing", "Total liability shall not exceed the fees paid.", True),
        ("liability_cap_missing", "Supplier's liability will not exceed $50,000.", True),
        ("confidentiality_missing", "Each party shall keep Confidential Information secret.", True),
        ("confidentiality_missing", "The parties will meet on Tuesday.", False),
        (
            "governing_law_missing",
            "This Agreement shall be construed under the laws of Ohio.",
            True,
        ),
        ("governing_law_missing", "This Agreement is governed by English law.", True),
        ("governing_law_missing", "The consultant shall invoice monthly.", False),
        (
            "governing_law_missing",
            "Signed under penalty of perjury under the laws of the State of California.",
            False,
        ),
        ("governing_law_missing", "This Agreement shall be governed and construed in Ohio.", True),
        ("dispute_resolution_missing", "Insurers must be licensed in any jurisdiction.", False),
        ("dispute_resolution_missing", "1523 Pacific Avenue, Santa Cruz, CA 95060", False),
        ("dispute_resolution_missing", "The venue for any action is Santa Cruz County.", True),
        ("confidentiality_missing", "The unconfidential parts are public.", False),
        ("ip_ownership_missing", "Their work production schedule is weekly.", False),
        (
            "dispute_resolution_missing",
            "Each party submits to the jurisdiction of the courts.",
            True,
        ),
        ("dispute_resolution_missing", "Disputes go to binding arbitration in Denver.", True),
        ("dispute_resolution_missing", "Venue shall be the courts of Dublin.", True),
        (
            "dispute_resolution_missing",
            "Any action shall be brought in the courts located in New York County.",
            True,
        ),
        (
            "dispute_resolution_missing",
            "Any lawsuit shall be filed in Franklin County, Ohio.",
            True,
        ),
        ("dispute_resolution_missing", "The annual report shall be filed in the registry.", False),
        ("dispute_resolution_missing", "Insurance forms are filed in the usual way.", False),
        ("ip_ownership_missing", "All work product is owned by the Client.", True),
        ("ip_ownership_missing", "The consultant shall invoice monthly.", False),
    ],
)
def test_absence_markers(rule_name: str, text: str, present: bool) -> None:
    rule = next(r for r in ABSENCE_RULES if r.name == rule_name)
    assert bool(rule.markers.search(text)) is present


@pytest.mark.parametrize(
    ("rule_name", "quote", "triggers"),
    [
        ("one_sided_termination", "COMMISSION may terminate on thirty-day notice", True),
        ("one_sided_termination", "The fee is paid monthly", False),
        ("auto_renewal", "This Agreement shall automatically renew for one year", True),
        ("auto_renewal", "Payment is due in thirty days", False),
        ("broad_indemnity", "Consultant shall indemnify and hold harmless the Commission", True),
        ("unilateral_change", "Company may modify these terms at its sole discretion", True),
        ("restrictive_covenant", "Consultant shall not compete with the Company", True),
        ("payment_risk", "Invoices are payable within 90 days", True),
        ("payment_risk", "Either party may terminate on notice", False),
    ],
)
def test_presence_triggers(rule_name: str, quote: str, triggers: bool) -> None:
    rule = next(r for r in PRESENCE_RULES if r.name == rule_name)
    assert bool(rule.trigger.search(quote)) is triggers
