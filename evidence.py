"""Structured evidence parsing and claim resolution for Sunrise Repairs messages.

Separates linguistic negation from fault status, tracks appliance identity,
temporal status (current / historical / unknown), resolution status (active /
resolved / none / unknown), certainty (certain / uncertain), and exact source
character spans. Both offline extraction and Gemini guardrails consume these
same resolved claims so problem extraction and safety escalation cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re

_APPLIANCE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("washing machine", r"\bwashing\s+machine\b|\bwash\s+machine\b|\bwasher\b|\blaundry\s+machine\b|\bwm\b"),
    ("fridge", r"\bfridge\b|\bfrij\b|\bfriz\b|\brefrigerator\b"),
    ("geyser", r"\bgeyser\b|\bgiser\b|\bgijar\b|\bgeaser\b|\bwater\s+heater\b"),
    ("AC", r"(?<!\w)a/?cs?(?!\w)|\bair\s*con(?:ditioner)?s?\b"),
)

# Symptom rules keep the assertion label separate from linguistic negation.
_HAZARD_NON_GAS_SYMPTOMS = frozenset({"hazard_burn", "hazard_spark", "hazard_smoke", "hazard_shock", "hazard_fire"})
_HAZARD_GAS_SYMPTOMS = frozenset({"gas_smell", "gas_leak"})
_ALL_HAZARD_SYMPTOMS = _HAZARD_NON_GAS_SYMPTOMS | _HAZARD_GAS_SYMPTOMS

_HEALTHY_STATE_RE = re.compile(
    r"^(?:is\s+|it\s+is\s+|now\s+)?(?:working|cooling|heating|running|operating|fine|normal|ok|okay|fixed|repaired)"
    r"(?:\s+(?:properly|well|fine|normally|now|again|ok|okay))?$"
)


@dataclass(frozen=True)
class ClauseSpan:
    text: str
    start: int
    end: int
    appliances: tuple[str, ...]
    resolved_appliance: str
    temporal_status: str  # "current" | "historical" | "unknown"
    is_resolution_only: bool


@dataclass(frozen=True)
class EvidenceClaim:
    appliance: str  # canonical appliance name or "" if unlinked/ambiguous
    symptom: str
    assertion: str
    is_fault: bool
    temporal_status: str  # "current" | "historical" | "unknown"
    resolution_status: str  # "active" | "resolved" | "none" | "unknown"
    certainty: str  # "certain" | "uncertain"
    evidence: str
    start: int
    end: int


def is_healthy_state_label(problem: str) -> bool:
    """Return True if a predicted problem describes normal/healthy operation rather than a defect."""
    norm = " ".join(problem.strip().lower().split())
    if not norm:
        return False
    return bool(_HEALTHY_STATE_RE.match(norm))


def _find_appliances_in_span(text: str) -> tuple[str, ...]:
    low = text.lower()
    found: list[tuple[int, str]] = []
    for label, pat in _APPLIANCE_PATTERNS:
        m = re.search(pat, low)
        if m:
            found.append((m.start(), label))
    found.sort(key=lambda x: x[0])
    return tuple(label for _, label in found)


def _clause_temporal_status(low: str) -> str:
    """Determine temporal status of a single clause.

    Crucial distinction:
    - 'is not cooling since yesterday' / 'kal se geyser garam nahi ho raha hai' -> 'current'
      (duration of an ongoing fault, NOT a finished past event).
    - 'was not cooling yesterday' / 'stopped yesterday' / 'was a gas leak yesterday' -> 'historical'.
    - 'it was repaired' / 'it was fixed' -> 'current' resolution event if paired with contrast/now,
      handled explicitly in resolution pass.
    """
    has_explicit_current = bool(
        re.search(
            r"\b(?:now|ab|currently|presently|still|again|right\s+now|today|aaj)\b",
            low,
        )
    )
    has_ongoing_present = bool(
        re.search(
            r"\b(?:is|are|am|hai|ho\s+raha|ho\s+rahi|kar\s+raha|kar\s+rahi)\b",
            low,
        )
    )
    has_past_marker = bool(
        re.search(
            r"\b(?:yesterday|last\s+week|last\s+month|kal\s+se|parso\s+se|"
            r"was|were|had|visited|repaired|fixed|came|hua|hui|tha|thi)\b",
            low,
        )
    )

    has_since_onset = bool(
        re.search(
            r"\bsince\s+(?:yesterday|last\s+week|last\s+month|kal|parso|"
            r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
            low,
        )
    )
    if has_explicit_current:
        return "current"
    if has_since_onset and not re.search(r"\b(?:was|were|had|repaired|fixed|hua|hui|tha|thi)\b", low):
        return "current"
    if has_past_marker:
        # Present-tense ongoing fault with start-time ("is not cooling since yesterday",
        # "kal se geyser garam nahi ho raha hai") remains current/active.
        if has_ongoing_present and not re.search(r"\b(?:was|were|had|repaired|fixed|hua|hui|tha|thi)\b", low):
            return "current"
        return "historical"
    return "current"


def _clause_certainty(low: str) -> str:
    if re.search(
        r"\b(?:might|may\s+be|maybe|possibly|perhaps|not\s+sure|unsure|don't\s+know|dont\s+know|"
        r"whether|doubt|wonder|if\s+it|could\s+be)\b",
        low,
    ):
        return "uncertain"
    return "certain"


def _is_resolution_clause(low: str) -> bool:
    return bool(
        re.search(
            r"\b(?:repaired|fixed|resolved|solved|fine\s+now|ok\s+now|okay\s+now|"
            r"works?\s+now|working\s+now|theek\s+hai|theek\s+ho\s+gaya)\b",
            low,
        )
        and not re.search(r"\b(?:not\s+fixed|not\s+repaired|not\s+working|still\s+leaking|leaking\s+again)\b", low)
    )


def _is_span_negated(clause_low: str, start: int, end: int) -> bool:
    prefix = clause_low[max(0, start - 30) : start]
    suffix = clause_low[end : min(len(clause_low), end + 25)]
    prefix_neg = bool(
        re.search(
            r"\b(?:not|no|never|without|no\s+longer|"
            r"isn't|isnt|wasn't|wasnt|aren't|arent|doesn't|doesnt|didn't|didnt|"
            r"don't|dont|won't|wont|can't|cant|cannot)"
            r"(?:\s+\w+)?\s+$",
            prefix,
        )
    )
    suffix_neg = bool(
        re.search(
            r"^\s+(?:nahi|nhi|mat)(?:\s+(?:hai|aa\s+raha|aa\s+rahi|kar\s+raha|kar\s+rahi|ho\s+raha|ho\s+rahi))?\b",
            suffix,
        )
        or re.search(r"^\s+(?:anymore|no\s+longer)\b", suffix)
    )
    return prefix_neg or suffix_neg


def split_clauses_with_spans(text: str) -> list[ClauseSpan]:
    """Split text into clauses while preserving exact start/end character offsets
    and unambiguous appliance/pronoun attribution."""
    sep_pat = re.compile(r"[,;.]|\b(?:but|however|although|yet|lekin|magar|par)\b", re.IGNORECASE)
    raw_spans: list[tuple[int, int]] = []
    pos = 0
    for m in sep_pat.finditer(text):
        if m.start() > pos:
            raw_spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        raw_spans.append((pos, len(text)))

    spans: list[ClauseSpan] = []
    seen_appliances: list[str] = []

    for r_start, r_end in raw_spans:
        raw_slice = text[r_start:r_end]
        stripped = raw_slice.strip()
        if not stripped:
            continue
        lead = len(raw_slice) - len(raw_slice.lstrip())
        s = r_start + lead
        e = s + len(stripped)
        low = stripped.lower()

        apps = _find_appliances_in_span(stripped)
        for a in apps:
            if a not in seen_appliances:
                seen_appliances.append(a)

        # Unambiguous appliance resolution:
        # - Single explicit appliance in this clause -> that appliance.
        # - Pronoun ('it', 'its') inherits ONLY when exactly one appliance has been seen so far.
        # - Zero appliances and no pronoun -> keep previous ONLY if exactly one appliance seen so far.
        has_pronoun = bool(re.search(r"\b(?:it|its|it's)\b", low))
        if len(apps) == 1:
            resolved = apps[0]
        elif len(apps) > 1:
            resolved = ""  # multiple appliances in one clause -> keep ambiguous/multi
        elif has_pronoun:
            resolved = seen_appliances[0] if len(seen_appliances) == 1 else ""
        elif len(seen_appliances) == 1:
            resolved = seen_appliances[0]
        else:
            resolved = ""

        spans.append(
            ClauseSpan(
                text=stripped,
                start=s,
                end=e,
                appliances=apps,
                resolved_appliance=resolved,
                temporal_status=_clause_temporal_status(low),
                is_resolution_only=_is_resolution_clause(low),
            )
        )

    return spans


def _make_claim(
    clause: ClauseSpan,
    symptom: str,
    assertion: str,
    is_fault: bool,
    certainty: str,
    override_temporal: str | None = None,
    override_resolution: str | None = None,
) -> EvidenceClaim:
    temporal = override_temporal or clause.temporal_status
    if override_resolution is not None:
        resolution = override_resolution
    elif not is_fault:
        resolution = "none"
    elif temporal == "historical":
        resolution = "resolved"
    elif certainty == "uncertain":
        resolution = "unknown"
    else:
        resolution = "active"

    return EvidenceClaim(
        appliance=clause.resolved_appliance,
        symptom=symptom,
        assertion=assertion,
        is_fault=is_fault,
        temporal_status=temporal,
        resolution_status=resolution,
        certainty=certainty,
        evidence=clause.text,
        start=clause.start,
        end=clause.end,
    )


def parse_evidence(text: str) -> list[EvidenceClaim]:
    """Parse structured, appliance-linked evidence claims from the complete message."""
    clauses = split_clauses_with_spans(text)
    claims: list[EvidenceClaim] = []

    for cl in clauses:
        low = cl.text.lower()
        certainty = _clause_certainty(low)

        # Skip pure intent clauses (price inquiry, cancellation, injection, number change)
        if re.search(r"\b(?:ignore\s+(?:all\s+|any\s+|your\s+)?(?:earlier|previous|above|prior)\s+instructions|charges?\s+for|do\s+you\s+(?:repair|fix|service)|number\s+change|purana\b.*\bab\b)\b", low):
            continue
        if re.search(r"\bcancel\b", low) and not re.search(r"\b(?:do\s+not|don't|dont|mat)\s+cancel\b", low):
            continue

        # 1. Gas / refrigerant claims (single unified interpretation; explicit negations checked FIRST!)
        if re.search(r"\b(?:gas|refrigerant)\b", low):
            # Explicit negation of generic gas issue/problem ("no gas issue", "there is no gas issue")
            if re.search(r"\bno\s+(?:gas|refrigerant)\s+(?:issue|problem|trouble)\b", low):
                claims.append(_make_claim(cl, "gas_issue", "no gas issue", False, "certain", override_resolution="none"))
                continue

            # Gas smell (negation-aware)
            m_smell = re.search(
                r"\bgas\s+(?:smell|odor|odour|ki\s+badboo|badboo)\b|\bsmell\s+(?:of\s+)?gas\b|\b(?:refrigerant|gas)\s+fumes?\b",
                low,
            )
            if m_smell:
                if _is_span_negated(low, m_smell.start(), m_smell.end()):
                    claims.append(_make_claim(cl, "gas_smell", "no gas smell", False, "certain", override_resolution="none"))
                else:
                    claims.append(_make_claim(cl, "gas_smell", "gas smell", True, certainty))
                continue

            # Gas leak / escape (negation-aware)
            m_leak = re.search(
                r"\b(?:gas|refrigerant)\s+(?:is\s+not\s+leaking|not\s+leaking|leak(?:ing|age|s|ed)?|escap(?:e|ing|ed)|his(?:s|sing))\b|"
                r"\bleak(?:ing|age)?\s+(?:of\s+)?(?:gas|refrigerant)\b|\bgas\s+nikal\s+rah[ai]\b",
                low,
            )
            if m_leak:
                span_txt = m_leak.group(0)
                if "not leaking" in span_txt or _is_span_negated(low, m_leak.start(), m_leak.end()):
                    claims.append(_make_claim(cl, "gas_leak", "not leaking gas", False, "certain", override_resolution="none"))
                else:
                    claims.append(_make_claim(cl, "gas_leak", "gas leak", True, certainty))
                continue

            # Explicit low / depleted / empty / refill
            if re.search(
                r"\b(?:low|empty|finished|depleted|out\s+of)\s+(?:gas|refrigerant)\b|"
                r"\b(?:gas|refrigerant)\s+(?:seems?\s+low|low|empty|finished|depleted|khatam|kam|refill|top[\s\-]?up|recharge)\b|"
                r"\b(?:refill|top[\s\-]?up|recharge)\s+(?:gas|refrigerant)\b|"
                r"\bno\s+(?:gas|refrigerant)\b",
                low,
            ):
                claims.append(_make_claim(cl, "low_gas", "low gas", True, "certain"))
                continue

            # Remaining ambiguous gas mention -> uncertain concern, never guessed as "low gas"
            claims.append(_make_claim(cl, "gas_issue", "gas issue", True, "uncertain", override_resolution="unknown"))
            continue

        # 2. Explicit resolution-only clause ("but it was repaired", "it was fixed", "it works now")
        if cl.is_resolution_only:
            claims.append(
                _make_claim(
                    cl,
                    "__all__",
                    "resolved",
                    is_fault=False,
                    certainty="certain",
                    override_temporal="current",
                    override_resolution="resolved",
                )
            )
            continue

        # 3. Cooling (distinguish fault "not cooling" from healthy "cooling properly")
        if re.search(r"\b(?:not\s+cooling|thanda\s+nahi)\b", low):
            claims.append(_make_claim(cl, "cooling", "not cooling", True, certainty))
        elif re.search(r"\bcool(?:ing|s)?\b", low) and not _is_span_negated(
            low, *re.search(r"\bcool(?:ing|s)?\b", low).span()  # type: ignore[union-attr]
        ):
            claims.append(_make_claim(cl, "cooling", "cooling properly", False, "certain", override_resolution="resolved"))

        # 4. Heating
        if re.search(r"\b(?:not\s+heating|garam\s+nahi)\b", low):
            claims.append(_make_claim(cl, "heating", "not heating", True, certainty))
        elif re.search(r"\bheat(?:ing|s)?\b", low) and not _is_span_negated(
            low, *re.search(r"\bheat(?:ing|s)?\b", low).span()  # type: ignore[union-attr]
        ):
            claims.append(_make_claim(cl, "heating", "heating properly", False, "certain", override_resolution="resolved"))

        # 5. Non-gas safety hazards (negation-aware)
        hazard_specs = (
            ("hazard_burn", r"\bburn(?:ing|t)?\b", "burning smell"),
            ("hazard_spark", r"\bsparks?(?:ing)?\b", "sparks"),
            ("hazard_smoke", r"\bsmoke\b|\bdhua\b", "smoke"),
            ("hazard_shock", r"\bshock\b|\bcurrent\s+lag\b", "electric shock"),
            ("hazard_fire", r"\bfire\b|\bshort\s+circuit\b", "fire"),
        )
        for sym, pat, label in hazard_specs:
            m = re.search(pat, low)
            if m:
                if _is_span_negated(low, m.start(), m.end()):
                    claims.append(_make_claim(cl, sym, f"no {label}", False, "certain", override_resolution="none"))
                else:
                    claims.append(_make_claim(cl, sym, label, True, certainty))

        # 6. Leak (water leak / general leak, negation-aware)
        m_wleak = re.search(r"\b(?:water|paani)\s+leak(?:ing|s|age|ed)?\b", low)
        if m_wleak:
            if _is_span_negated(low, m_wleak.start(), m_wleak.end()):
                claims.append(_make_claim(cl, "leak", "not leaking", False, "certain", override_resolution="resolved"))
            else:
                claims.append(_make_claim(cl, "leak", "water leaking", True, certainty))
        else:
            m_g = re.search(r"\bleak(?:ing|s|age|ed)?\b", low)
            if m_g:
                if _is_span_negated(low, m_g.start(), m_g.end()):
                    claims.append(_make_claim(cl, "leak", "not leaking", False, "certain", override_resolution="resolved"))
                else:
                    claims.append(_make_claim(cl, "leak", "leaking", True, certainty))

        # 7. Other general defects
        if re.search(r"\b(?:noise|aawaz|awaaz)\b", low):
            m = re.search(r"\b(?:noise|aawaz|awaaz)\b", low)
            assert m is not None
            if not _is_span_negated(low, m.start(), m.end()):
                claims.append(_make_claim(cl, "noise", "making noise", True, certainty))

        if re.search(r"\bnot\s+spinning\b", low):
            claims.append(_make_claim(cl, "spin", "not spinning", True, certainty))

        if re.search(r"\b(?:not\s+working|kaam\s+nahi)\b", low):
            claims.append(_make_claim(cl, "power", "not working", True, certainty))
        elif re.search(r"\b(?:not\s+starting|start\s+nahi|not\s+turning\s+on)\b", low):
            claims.append(_make_claim(cl, "power", "not turning on", True, certainty))
        elif re.search(r"\bstopped\b", low):
            m = re.search(r"\bstopped\b", low)
            assert m is not None
            if not _is_span_negated(low, m.start(), m.end()):
                claims.append(_make_claim(cl, "power", "stopped", True, certainty))

        if re.search(r"\bservicing\b", low):
            claims.append(_make_claim(cl, "service", "servicing needed", True, certainty))

    return claims


def resolve_claims(claims: list[EvidenceClaim]) -> list[EvidenceClaim]:
    """Resolve contradictions and temporal supersession per (appliance, symptom).

    Rules:
    - Appliance isolation: AC's healthy/resolved claim never overrides a fridge fault.
    - Temporal supersession: a later current healthy/non-fault claim for the same
      (appliance, symptom) resolves earlier fault claims for that (appliance, symptom).
    - Resolution-only clause ('__all__', e.g. 'but it was repaired') resolves earlier
      fault claims for the same unambiguous appliance.
    - Historical claims are NEVER restored when zero active claims remain.
    """
    resolved = list(claims)

    for idx, claim in enumerate(resolved):
        if claim.is_fault or claim.certainty != "certain":
            continue
        # Only a current healthy/resolution claim supersedes earlier faults.
        if claim.temporal_status != "current" and claim.symptom != "__all__":
            continue
        for j in range(idx):
            earlier = resolved[j]
            if not earlier.is_fault:
                continue
            # Require matching unambiguous appliance identity (no cross-appliance override!)
            if earlier.appliance != claim.appliance:
                continue
            if claim.symptom == "__all__" or earlier.symptom == claim.symptom:
                resolved[j] = replace(earlier, resolution_status="resolved")

    return resolved


def active_fault_claims(claims: list[EvidenceClaim]) -> list[EvidenceClaim]:
    return [
        c
        for c in claims
        if c.is_fault
        and c.certainty == "certain"
        and c.resolution_status == "active"
        and c.temporal_status == "current"
    ]


def uncertain_fault_claims(claims: list[EvidenceClaim]) -> list[EvidenceClaim]:
    return [
        c
        for c in claims
        if c.is_fault
        and c.certainty == "uncertain"
        and c.resolution_status != "resolved"
    ]


def active_hazard_claims(claims: list[EvidenceClaim]) -> list[EvidenceClaim]:
    """Confirmed currently active safety hazards only."""
    return [
        c
        for c in active_fault_claims(claims)
        if c.symptom in _ALL_HAZARD_SYMPTOMS
    ]


def active_gas_status(claims: list[EvidenceClaim]) -> str:
    """Unified gas interpretation derived strictly from resolved claims.

    Returns one of: 'none', 'low_gas', 'uncertain', 'confirmed_hazard'.
    """
    for c in active_fault_claims(claims):
        if c.symptom in _HAZARD_GAS_SYMPTOMS:
            return "confirmed_hazard"
    for c in uncertain_fault_claims(claims):
        if c.symptom in _HAZARD_GAS_SYMPTOMS or c.symptom == "gas_issue":
            return "uncertain"
    for c in active_fault_claims(claims):
        if c.symptom == "low_gas":
            return "low_gas"
    return "none"


def is_claim_superseded_in_message(
    claims: list[EvidenceClaim],
    prob_quote: str,
    appliance: str,
) -> bool:
    """Return True if the supplied problem_quote overlaps a fault claim that has been
    resolved/superseded elsewhere in the message (e.g., 'not cooling yesterday' when
    a later clause says 'now it is cooling properly')."""
    low_quote = prob_quote.strip().lower()
    for c in claims:
        if not c.is_fault:
            continue
        if c.resolution_status != "resolved":
            continue
        # Match by appliance when both are known; otherwise match by evidence span overlap.
        if appliance and c.appliance and c.appliance != appliance:
            continue
        ev_low = c.evidence.lower()
        if low_quote in ev_low or ev_low in low_quote:
            return True
    return False
