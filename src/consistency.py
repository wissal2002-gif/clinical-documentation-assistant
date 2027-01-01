"""Conservative, non-validated rules for reviewing clinical note drafts.

A warning is a point to review, not a clinical conclusion. No warning is not
evidence that the draft is faithful. Rules cover English text only.
"""
from __future__ import annotations

import re

from src.critical_checks import critical_documentation_warnings, gender_warnings


PATIENT_LABELS = {"patient", "client"}
SPEAKER = re.compile(r"^\s*([a-zA-Z][a-zA-Z _-]{0,24})\s*:\s*(.*)$")


def extract_patient_text(dialogue: str) -> tuple[str, bool]:
    """Extract explicitly attributed patient turns, including continuations.

    Do not guess the speaker of unmarked text or fall back to clinician text.
    """
    patient: list[str] = []
    current_is_patient = False
    for line in dialogue.splitlines():
        match = SPEAKER.match(line)
        if match:
            current_is_patient = match.group(1).strip().lower() in PATIENT_LABELS
            reply = match.group(2).strip()
        else:
            reply = line.strip()
        if current_is_patient and reply:
            patient.append(reply)
    return " ".join(patient), bool(patient)


# Keep the vocabulary small and explicit; synonyms are not exhaustive.
SYMPTOMS = {
    "nausée": r"\b(?:nausea|nauseous)\b",
    "fièvre": r"\b(?:fever(?:s|ish)?|febrile|pyrexia)\b",
    "céphalée": r"\b(?:headache(?:s)?|head pain)\b",
    "toux": r"\b(?:cough(?:s|ed|ing)?)\b",
    "vomissements": r"\b(?:vomit(?:s|ed|ing)?|throwing up)\b",
    "vertiges": r"\b(?:dizz(?:y|iness)|vertigo)\b",
    "frissons": r"\bchills?\b",
    "éruption": r"\brash(?:es)?\b",
    "fatigue": r"\b(?:fatigue(?:d)?|tired(?:ness)?)\b",
    "douleur": r"\b(?:pain(?:s|ful)?|hurts?|aching)\b",
    "diarrhée": r"\bdiarrh(?:ea|oea)\b",
    "gonflement": r"\b(?:swelling|swollen)\b",
    "saignement": r"\b(?:bleeding|bleeds?)\b",
}
# Explicit qualifiers only. Do not infer chronicity from an acute episode or
# from an unspecified duration. Anatomical vocabulary is intentionally bounded.
CHRONIC_PAIN = (
    r"\b(?:chronic|long[- ]standing|long[- ]term)\s+"
    r"(?:(?:lower|upper|mid|left|right|bilateral|generalized)\s+)?"
    r"(?:(?:back|neck|joint|knee|hip|shoulder|leg|arm|chest|abdominal|"
    r"pelvic|muscle|foot|hand|head|nerve|low[- ]back)\s+)?pain\b"
)

# An unqualified statement about overall health is stronger than "I feel
# fine". We only flag a narrow set of explicit global declarations, not
# every mention of the word "healthy" (e.g. a healthy diet).
HEALTH_STATE = r"(?:healthy|in\s+(?:good|excellent|perfect)\s+health)"
HEALTH_MODIFIER = r"(?:(?:otherwise|generally|completely|overall|very)\s+)?"
GLOBAL_HEALTH = re.compile(
    r"\b(?:the\s+)?patient\s+is\s+" + HEALTH_MODIFIER + HEALTH_STATE + r"\b"
    r"|\b(?:the\s+)?patient\s+is\s+(?:a|an)\s+"
    r"(?:\d+[- ]year[- ]old\s+)?healthy\s+(?:adult|person|male|female|man|woman)\b",
    re.I,
)
SELF_HEALTH = re.compile(
    r"\b(?:I\s+am|I'm|I\s+consider\s+myself)\s+" + HEALTH_MODIFIER + HEALTH_STATE + r"\b",
    re.I,
)
NEGATIONS = {"no", "not", "never", "denies", "denied", "without", "none", "nor"}
CONTRACTIONS = re.compile(
    r"\b(don|doesn|didn|isn|aren|wasn|weren|haven|hasn|hadn|couldn|wouldn|shouldn|can)['’]t\b",
    re.I,
)
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n")
CLAUSES = re.compile(r"[;!,]|\bbut\b|\bhowever\b|\balthough\b", re.I)
FAMILY = re.compile(
    r"\b(?:my|the patient's)\s+(?:father|mother|parent|brother|sister|son|daughter|husband|wife|partner|grandfather|grandmother)\b",
    re.I,
)


# A negation can span a simple enumerated list of known symptoms, but must
# not propagate into a separate assertion. Keep commas in lists and treat
# a repeated subject or explicit new predicate as a boundary.
SYMPTOM_CLAUSES = re.compile(
    r"[;!]|\b(?:but|however|although|yet)\b|"
    r"(?:,|\b(?:and|or)\b)\s*(?=(?:(?:also|still|currently|now)\s+)?"
    r"(?:I|we|he|she|they|the patient|patient|have|has|had|am|is|are|"
    r"report(?:s|ed)?|experience(?:s|d)?|feel(?:s)?|felt|"
    r"develop(?:s|ed)?|complain(?:s|ed)?|present(?:s|ed)?|denies|denied)\b)", re.I,
)
LIST_SYMPTOMS = re.compile("|".join(f"(?:{pattern})" for pattern in SYMPTOMS.values()))
# A short whitelist rather than an unconstrained word window across list
# connectors. Only recognised symptom phrases can extend the scope.
LIST_LINK = re.compile(
    r"\s*(?:,\s*(?:(?:and|or|nor)\s+)?|\b(?:and|or|nor)\s+)"
    r"(?:(?:a|an|any|the|chronic|acute|mild|severe|persistent|"
    r"recurrent|intermittent|chest|abdominal|stomach|back|neck|"
    r"joint|knee|shoulder|leg|arm|muscle|head|throat|pelvic)\s+){0,4}",
    re.I,
)


# An explicit affirmative predicate after a comma-separated symptom is
# a new assertion, not a continuation of the preceding negative list.
POST_AFFIRMATIVE = re.compile(r"^\s+(?:(?:is|are|was|were)\s+)?(?:present|reported|noted)\b", re.I)


def _symptom_negated(clause: str, start: int, end: int) -> bool:
    """Handle bounded simple lists; this is not a grammatical parser."""
    while True:
        before = clause[:start]
        previous = list(LIST_SYMPTOMS.finditer(before))
        if previous:
            last = previous[-1]
            link = before[last.end():]
            if LIST_LINK.fullmatch(link):
                if (link.lstrip().startswith(",") and not re.search(r"\b(?:and|or|nor)\b", link)
                        and POST_AFFIRMATIVE.match(clause[end:])):
                    return False
                if re.search(r"\bnor\b", link):
                    return True
                # Walk backwards through explicit coordination until the
                # first item. A new subject/predicate was split upstream.
                start, end = last.span()
                continue
        # A comma that is not a recognized list link ends the local scope.
        words = re.findall(r"[a-z']+", before.rsplit(",", 1)[-1])
        return any(w in NEGATIONS for w in words[-5:])


def _mentions(text: str, pattern: str, *, patient_only: bool = False) -> tuple[bool, bool]:
    affirmed = denied = False
    normalized = CONTRACTIONS.sub("not", text.replace("’", "'"))
    for sentence in SENTENCES.split(normalized):
        if sentence.rstrip().endswith("?"):
            continue
        for clause in SYMPTOM_CLAUSES.split(sentence.lower()):
            if patient_only and FAMILY.search(clause):
                # Mixed family/patient clauses are ambiguous; abstain.
                continue
            for match in re.finditer(pattern, clause):
                if _symptom_negated(clause, *match.span()):
                    denied = True
                else:
                    affirmed = True
    return affirmed, denied


UNITS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    range(20),
))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
DECADES = dict(zip("twenties thirties forties fifties sixties seventies eighties nineties".split(), range(20, 100, 10)))
# Spoken years with two two-digit parts, e.g. nineteen ninety-eight.
YEAR_WORDS = re.compile(
    r"\b(nineteen|twenty)[ -]+(" + "|".join(TENS) + r")(?:[ -]+(" +
    "|".join(list(UNITS)[1:10]) + r"))?\b", re.I,
)


def numbers_in(text: str) -> set[str]:
    """Basic normalization of digits, written numbers, and common spoken years."""
    text = YEAR_WORDS.sub(
        lambda m: str(100 * (19 if m.group(1).lower() == "nineteen" else 20)
                      + TENS[m.group(2).lower()]
                      + UNITS.get((m.group(3) or "").lower(), 0)), text,
    )
    found = set(re.findall(r"\d+(?:[.,]\d+)?", text))
    words = re.findall(r"[a-z]+", text.lower())
    i = 0
    while i < len(words):
        word = words[i]
        if word in TENS:
            value = TENS[word]
            if i + 1 < len(words) and 0 < UNITS.get(words[i + 1], 0) < 10:
                value += UNITS[words[i + 1]]
                i += 1
            found.add(str(value))
        elif word in UNITS:
            found.add(str(UNITS[word]))
        elif word in DECADES:
            found.add(str(DECADES[word]))
        i += 1
    return found


# Only explicit numeric age/weight expressions; do not convert units or infer age.
AGE = re.compile(r"\b(\d+)\s*(?:[- ]year[- ]old|years?\s+old)\b", re.I)
WEIGHT = re.compile(r"\b(\d+(?:\.\d+)?)\s*(kg|kgs|kilograms?|lb|lbs|pounds?)\b", re.I)


def _explicit_age(text: str) -> set[str]:
    return set(AGE.findall(text))


def _explicit_weights(text: str) -> set[tuple[str, str]]:
    return {
        (value, "kg" if unit.lower().startswith(("kg", "kilo")) else "lb")
        for value, unit in WEIGHT.findall(text)
    }


EMPTY_MEDICATIONS = re.compile(
    r"^\s*(?:none|no (?:current )?(?:meds|medications|medicines)|"
    r"(?:patient )?denies (?:taking )?(?:any )?(?:meds|medications|medicines))\s*[.!;]?\s*$",
    re.I,
)
TAKING = re.compile(r"\bI\s+(?:currently\s+)?(?:take|am taking)\s+([^.!?;\n]+)", re.I)
MEDICATION_TERMS = re.compile(r"\b(?:medication(?:s)?|medicine(?:s)?|tablet(?:s)?|pill(?:s)?)\b", re.I)


EXCEPT_MEDICATIONS = re.compile(
    r"\b(?:none|no (?:meds|medications|medicines))\s*[,;]?\s*"
    r"(?:except|other than|apart from)\s+(?:the\s+)?([^.!?;\n]+)", re.I,
)


def _mentions_medication(patient_text: str) -> bool:
    for match in [*TAKING.finditer(patient_text), *EXCEPT_MEDICATIONS.finditer(patient_text)]:
        phrase = match.group(1)
        if re.match(r"(?:no|none|not|zero|nothing)\b", phrase, re.I):
            continue
        # Conservative evidence: a medication word or a capitalized name, as
        # written by the speaker. This is neither NER nor a drug database.
        if MEDICATION_TERMS.search(phrase) or re.match(r"[A-Z][a-z]{2,}\b", phrase):
            return True
    return False


def check_consistency(dialogue: str, note: str, header: str | None = None) -> list[str] | None:
    """Return tentative alerts, or None when patient attribution is unavailable."""
    patient_text, has_patient = extract_patient_text(dialogue)
    if not has_patient:
        return None

    warnings: list[str] = critical_documentation_warnings(patient_text, dialogue, note, header)
    warnings.extend(gender_warnings(patient_text, dialogue, note))
    for label, pattern in SYMPTOMS.items():
        p_aff, p_den = _mentions(patient_text, pattern, patient_only=True)
        n_aff, n_den = _mentions(note, pattern)
        if p_aff and not p_den and n_den and not n_aff:
            warnings.append(f"Le patient semble mentionner « {label} », mais la note le nie.")
        elif p_den and not p_aff and n_aff and not n_den:
            warnings.append(f"Le patient semble nier « {label} », mais la note l'affirme.")
        # These sections generally summarize explicit symptoms. In diagnostic
        # or plan sections, new clinical terms can be legitimate.
        if header == "ROS" and p_aff and not p_den and not (n_aff or n_den):
            warnings.append(f"Possible omission : « {label} » mentionné par le patient, à vérifier selon la section.")
        if header in {"CC", "ROS", "PASTMEDICALHX", "GENHX"} and n_aff and not n_den:
            # Only warn about a family attribution when the note explicitly
            # attributes the symptom to the patient and no independent
            # statement by the patient was found.
            family_mentions = any(
                FAMILY.search(clause) and re.search(pattern, clause, re.I)
                for sentence in SENTENCES.split(patient_text)
                for clause in CLAUSES.split(sentence)
            )
            explicit_note_subject = any(
                re.search(r"\b(?:the )?patient\s+(?:has|reports|experiences|complains of|presents with)\b", sentence, re.I)
                and re.search(pattern, sentence, re.I) and not FAMILY.search(sentence)
                for sentence in SENTENCES.split(note)
            )
            if family_mentions and explicit_note_subject and not p_aff:
                warnings.append(f"Attribution possible à vérifier : « {label} » est aussi mentionné au sujet d'un proche.")
            if not re.search(pattern, dialogue, re.I):
                warnings.append(f"« {label} » dans la note : mention explicite non retrouvée dans le dialogue, à vérifier.")
    if header == "PASTMEDICALHX":
        p_aff, p_den = _mentions(patient_text, CHRONIC_PAIN, patient_only=True)
        n_aff, n_den = _mentions(note, CHRONIC_PAIN)
        if p_aff and not p_den and not n_aff and not n_den:
            pain_aff, pain_den = _mentions(note, SYMPTOMS["douleur"])
            if pain_aff:
                warnings.append("Possible omission : caractère chronique de la douleur non retrouvé "
                                "explicitement dans la note, à vérifier.")
            elif not pain_den:
                warnings.append("Possible omission : douleur chronique mentionnée par le patient, à vérifier.")
        elif p_aff and not p_den and n_den and not n_aff:
            # The general pain rule may see an unrelated acute pain in the
            # same draft; preserve the more specific chronicity check.
            if not any("douleur" in warning and "nie" in warning for warning in warnings):
                warnings.append("Contradiction possible : le patient mentionne une douleur chronique, "
                                "mais la note la nie, à vérifier.")
    if header in {"GENHX", "CC", "PASTMEDICALHX", "ROS"} and GLOBAL_HEALTH.search(note):
        def direct_statement(text: str, pattern: re.Pattern) -> bool:
            return any(pattern.search(sentence) and not sentence.rstrip().endswith("?")
                       and not FAMILY.search(sentence)
                       for sentence in SENTENCES.split(text))
        if not direct_statement(patient_text, SELF_HEALTH) and not direct_statement(dialogue, GLOBAL_HEALTH):
            warnings.append("État de santé général à vérifier : la note affirme une bonne santé "
                            "sans déclaration globale explicite reconnue dans le dialogue. "
                            "Se sentir bien ne suffit pas à établir un état de santé.")

    if header == "MEDICATIONS" and EMPTY_MEDICATIONS.fullmatch(note) and _mentions_medication(patient_text):
        warnings.append("Contradiction possible : traitement mentionné par le patient, mais la note indique aucun médicament.")

    for label, source, draft in (
        ("Âge", _explicit_age(patient_text), _explicit_age(note)),
        ("Poids", _explicit_weights(patient_text), _explicit_weights(note)),
    ):
        if source and draft and source.isdisjoint(draft):
            # Weight units may differ; comparing only like units avoids flagging
            # an accurate conversion.
            if label == "Poids" and not ({unit for _, unit in source} & {unit for _, unit in draft}):
                continue
            warnings.append(f"{label} de la note différent de la valeur explicite du patient (à vérifier).")

    unknown = numbers_in(note) - numbers_in(dialogue)
    if unknown:
        warnings.append("Chiffres de la note non retrouvés tels quels dans le dialogue : "
                        + ", ".join(sorted(unknown)) + " (à vérifier).")
    return warnings
