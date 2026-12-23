"""The contract terms we extract. Adding a term is one more entry here, nothing else."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    name: str  # stable key stored in the database and returned by the API
    label: str  # human-readable name
    description: str  # what the model should look for and how to phrase the value
    query: str  # what we search the contract for to find the relevant excerpts
    # Contracts name the parties and dates in the opening paragraph, which a keyword or
    # semantic search can miss, so these fields also see the first chunks of the document.
    opening_chunks: int = 0
    # True for terms that are only useful as a concrete date or duration: a template blank
    # such as "(DATE)" inside the value then means "not stated" rather than a partial answer.
    needs_concrete_value: bool = False


FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec(
        "parties",
        "Parties",
        "The legal names of the parties to the agreement and their roles "
        "(for example 'Acme Ltd (Supplier); Beta Inc (Customer)'). Separate parties with '; '.",
        "agreement between parties made by and between the undersigned",
        opening_chunks=2,
    ),
    FieldSpec(
        "effective_date",
        "Effective date",
        "The date the agreement takes effect. Copy the date as written; do not guess.",
        "effective date agreement takes effect commencement date",
        opening_chunks=1,
        needs_concrete_value=True,
    ),
    FieldSpec(
        "term",
        "Term",
        "How long the agreement lasts, or its end date.",
        "term of agreement duration expires ends initial term",
        opening_chunks=1,
        needs_concrete_value=True,
    ),
    FieldSpec(
        "renewal",
        "Renewal",
        "Whether and how the agreement renews or can be extended "
        "(automatic renewal, renewal period, opt-out notice).",
        "renewal automatically renew extended extension renewal term",
    ),
    FieldSpec(
        "termination_notice",
        "Termination notice period",
        "The written notice a party must give to terminate the agreement. If different parties "
        "have different notice periods, include each, for example "
        "'Commission: 30 days (convenience); Consultant: 120 days'.",
        "terminate termination notice period days written notice",
    ),
    FieldSpec(
        "payment_terms",
        "Payment terms",
        "When and how payment is due (for example 'net 30 days from invoice').",
        "payment due COMMISSION shall pay within days of receipt of invoice final billing",
    ),
    FieldSpec(
        "liability_cap",
        "Liability cap",
        "The maximum amount or limit of a party's liability, if the agreement sets one.",
        "limitation of liability liable shall not exceed cap damages",
    ),
    FieldSpec(
        "governing_law",
        "Governing law",
        "The state, country or jurisdiction whose law governs the agreement, and the venue "
        "for disputes if stated.",
        "governing law governed by laws of jurisdiction venue disputes",
    ),
)

FIELDS_BY_NAME = {spec.name: spec for spec in FIELDS}
