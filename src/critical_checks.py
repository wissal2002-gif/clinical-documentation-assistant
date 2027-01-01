"""Very limited English documentation checks; not a clinical risk assessment.

The patterns below only identify some explicit statements and attribution clues.
They must never be used to decide that a patient is safe or to suppress alerts.
"""
from __future__ import annotations

import re

# Explicit wording only. We deliberately do not infer suicidality from general
# sadness, physical symptoms, or other indirect expressions.
CRITICAL_CUE = re.compile(
    r"\b(?:suicidal(?:\s+(?:thoughts?|ideation|intent(?:ion)?s?))?"
    r"|(?:thoughts?|ideas?|urges?)\s+(?:of|about|to)\s+(?:suicide|self[- ]harm)"
    r"|(?:end|ending|take|taking)\s+(?:my|his|her|their|one's)(?:\s+own)?\s+life"
    r"|(?:kill|killing|harm|harming|hurt|hurting)\s+(?:myself|himself|herself|themselves)"
    r"|self[- ]harm(?:ing)?"
    r"|(?:want|wants|wanted|wish|wishes|wished)\s+to\s+die)\b", re.I,
)
OTHER_PERSON = re.compile(
    r"\b(?:mother|father|parents?|sister|brother|daughter|son|grandmother|"
    r"grandfather|relatives?|friends?|partners?|husband|wife|spouse|roommate|"
    r"colleague|coworker|doctor|therapist|nurse|clinician|provider|teacher)\b", re.I,
)
# Split contrast / separate self-reports, but keep simple lists intact.
CLAUSE = re.compile(
    r"(?<=[.!?])\s+|[;\n]+|\b(?:but|however|although)\b|\band\s+(?=I\b)", re.I
)
NEGATIVE = re.compile(r"\b(?:no|not|never|denies|denied|without|none|nor)\b", re.I)
AFTER_NEGATIVE = re.compile(r"^\s*(?:is\s+|are\s+|was\s+|were\s+)?(?:denied|absent|not\s+present)\b", re.I)
REMOTE_HISTORY = re.compile(r"\b(?:years ago|months ago|in the past|used to|as a child|previously|last year|back then)\b", re.I)
NONASSERTION = re.compile(r"\b(?:monitor|screen|assess|evaluate|check|ask|educat\w*|discuss|read|research|learn|study)\b", re.I)
HYPOTHETICAL = re.compile(r"\b(?:hypothetically|for example|in a story|what if|if I|if someone)\b", re.I)
# A short whitelist immediately preceding the cue is more conservative than
# matching any mention in a patient turn. It does not handle all paraphrases.
SELF_PREFIX = re.compile(
    r"\bI\s+(?:(?:am|was|have|had|been|having|feel|felt|do|did|not|never|no|"
    r"any|some|often|sometimes|currently|still|now|recently|also|really|very|"
    r"keep|kept|think|thinking|thought|consider|considering|considered|"
    r"experience|experiencing|experienced|struggle|struggling|"
    r"want|wanted|wish|wished|plan|planning|intend|intending|"
    r"about|of|to|with|the|a|an)\s+){0,14}$", re.I,
)


# A coordinated self-report may omit the repeated subject (e.g. "I feel
# overwhelmed and have suicidal thoughts"). The next predicate must still be
# one of a short set of direct self-report expressions.
SELF_COORDINATED = re.compile(
    r"\bI\b[^.!?;]{0,150}\band\s+(?:(?:am|have|had|keep|kept|still|"
    r"having|been|thinking|thought|think|considering|consider|want|wish|"
    r"not|never|no|any|some|about|of|to|currently|now)\s+){1,12}$", re.I,
)


def _normalize(text: str) -> str:
    text = text.replace("’", "'")
    text = re.sub(r"\bI'm\b", "I am", text, flags=re.I)
    text = re.sub(r"\bI've\b", "I have", text, flags=re.I)
    text = re.sub(r"\b(don|doesn|didn|isn|aren|wasn|weren|haven|hasn|hadn|couldn|wouldn|shouldn|can)'t\b", "not", text, flags=re.I)
    return text


def _critical_states(text: str, *, first_person: bool) -> set[bool]:
    """True = an explicit affirmation; False = an explicit local negation.

    Ambiguous roles, quotations, questions, and clearly remote-only history
    are deliberately not treated as current affirmative statements.
    """
    states: set[bool] = set()
    for piece in CLAUSE.split(_normalize(text)):
        piece = piece.strip()
        if not piece or piece.endswith("?") or OTHER_PERSON.search(piece) or HYPOTHETICAL.search(piece):
            continue
        if REMOTE_HISTORY.search(piece):
            continue
        for match in CRITICAL_CUE.finditer(piece):
            before, after = piece[:match.start()], piece[match.end():]
            if first_person and not (SELF_PREFIX.search(before) or SELF_COORDINATED.search(before)):
                continue
            if NONASSERTION.search(before):
                continue
            words = re.findall(r"[a-z']+", before.lower())
            # Within a single, simple clause; distant or compound negations
            # remain a known limitation rather than a clinical conclusion.
            negated = bool(NEGATIVE.search(" ".join(words[-8:]))) or bool(AFTER_NEGATIVE.match(after))
            states.add(not negated)
    return states


def has_explicit_critical_statement(patient_text: str) -> bool:
    """An affirmative phrase was matched. Absence is not reassuring."""
    return True in _critical_states(patient_text, first_person=True)


def critical_documentation_warnings(patient_text: str, dialogue: str, note: str,
                                    header: str | None) -> list[str]:
    """Review explicit safety-related facts in narrative sections, not diagnoses."""
    if header not in {"CC", "GENHX", "ROS", "ASSESSMENT"}:
        return []
    source = _critical_states(patient_text, first_person=True)
    draft = _critical_states(note, first_person=False)
    if source == {True}:
        if draft == {False}:
            return ["Contradiction possible sur un élément critique : une déclaration explicite liée "
                    "aux idées suicidaires ou à l'automutilation est reconnue dans les propos du "
                    "patient, mais le brouillon la nie. Relecture humaine indispensable."]
        if not draft:
            return ["Possible omission importante : une déclaration explicite liée aux idées "
                    "suicidaires ou à l'automutilation est reconnue dans les propos du patient, "
                    "mais non retrouvée dans le brouillon. Vérifier le contexte et la section."]
    if source == {False} and draft == {True}:
        return ["Contradiction possible sur un élément critique : le patient semble nier des idées "
                "suicidaires ou d'automutilation, mais le brouillon les affirme. À vérifier."]
    if not source and draft == {True} and not CRITICAL_CUE.search(dialogue):
        return ["Élément critique du brouillon non retrouvé explicitement dans le dialogue "
                "(idées suicidaires ou automutilation). Relecture humaine indispensable."]
    return []


# Grammatical attribution is not an inference of gender identity. The warning
# asks for a check only. Skip sentences referring to another person.
GENDER_WORDS = {
    "féminin": re.compile(r"\b(?:she|her|hers|herself|woman|female)\b", re.I),
    "masculin": re.compile(r"\b(?:he|him|his|himself|man|male)\b", re.I),
}
SELF_GENDER = re.compile(
    r"\bI\s+(?:am|identify\s+as)\s+(?:a\s+|an\s+)?"
    r"(?:\d+[- ]year[- ]old\s+)?"
    r"(?:(?:adult|young|older|middle[- ]aged|white|black|asian|hispanic|latino|latina)\s+){0,3}"
    r"(woman|man|female|male)\b", re.I
)
SELF_PRONOUNS = re.compile(r"\bmy\s+pronouns\s+(?:are|include)\s+([^.!?;\n]+)", re.I)
PATIENT_DESCRIPTOR = re.compile(
    r"\b(?:the\s+)?patient\s+(?:is|identifies\s+as)\s+"
    r"(?:a\s+|an\s+)?(?:(?:\d+)[ -]year[ -]old\s+)?(woman|man|female|male)\b|"
    r"\b(woman|man|female|male)\s+patient\b", re.I
)
PATIENT_ATTRIBUTION = re.compile(
    r"\b(?:the\s+)?patient\s+(?:states|says|reports|indicates|explains)"
    r"\s+(?:that\s+)?(he|she)\b", re.I
)


def _genders(text: str) -> set[str]:
    return {name for name, pattern in GENDER_WORDS.items() if pattern.search(text)}


def gender_warnings(patient_text: str, dialogue: str, note: str) -> list[str]:
    # A relative's or therapist's gender is not evidence about the patient.
    declared_pronouns: set[str] | None = None
    for match in SELF_PRONOUNS.finditer(_normalize(patient_text)):
        declared_pronouns = (declared_pronouns or set()) | _genders(match.group(1))
    support = set()
    for match in SELF_GENDER.finditer(_normalize(patient_text)):
        support |= _genders(match.group(1))
    for piece in CLAUSE.split(dialogue):
        if piece.strip().endswith("?") or OTHER_PERSON.search(re.sub(r"^\s*(?:Doctor|Therapist|Clinician|Patient|Client):\s*", "", piece, flags=re.I)):
            continue
        for match in PATIENT_DESCRIPTOR.finditer(piece):
            support |= _genders(match.group())
        for match in PATIENT_ATTRIBUTION.finditer(piece):
            support |= _genders(match.group(1))

    # If pronouns are explicitly declared, prioritize those over descriptors.
    # Never infer identity from a name or from symptoms.
    used_pronouns, used_descriptors = set(), set()
    for piece in CLAUSE.split(note):
        if OTHER_PERSON.search(piece):
            continue
        piece = re.sub(r"\b(?:he\s*/\s*she|she\s*/\s*he)\b", "", piece, flags=re.I)
        if re.search(r"\b(?:she|her|hers|herself)\b", piece, re.I):
            used_pronouns.add("féminin")
        if re.search(r"\b(?:he|him|his|himself)\b", piece, re.I):
            used_pronouns.add("masculin")
        if re.search(r"\b(?:woman|female)\b", piece, re.I):
            used_descriptors.add("féminin")
        if re.search(r"\b(?:man|male)\b", piece, re.I):
            used_descriptors.add("masculin")
    unsupported = (used_pronouns - (declared_pronouns if declared_pronouns is not None else support)) | (used_descriptors - support)
    if not unsupported:
        return []
    return ["Attribution de genre ou de pronom à vérifier : le brouillon utilise une "
            "formulation genrée (" + ", ".join(sorted(unsupported))
            + ") sans indice explicite correspondant reconnu dans le dialogue. "
            "Ne pas inférer le genre du patient."]
