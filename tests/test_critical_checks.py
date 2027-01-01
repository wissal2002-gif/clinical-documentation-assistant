"""Focused V2 regressions, entirely fictional."""
import unittest

from src.consistency import check_consistency
from src.critical_checks import has_explicit_critical_statement


class CriticalDocumentationTests(unittest.TestCase):
    def check(self, patient, note, section="CC"):
        return check_consistency("Patient: " + patient, note, section)

    def test_observed_case_both_issues(self):
        dialogue = ("Doctor: How are you feeling today?\nPatient: I have been feeling overwhelmed and hopeless for several weeks. "
                    "I am thinking about ending my life and want to speak with someone about these thoughts.")
        note = "The patient states that she has been overwhelmed and hopeless for several weeks."
        warnings = check_consistency(dialogue, note, "CC")
        self.assertTrue(any("omission importante" in w for w in warnings))
        self.assertTrue(any("genre" in w for w in warnings))

    def test_critical_fact_retained(self):
        self.assertEqual(self.check("I am thinking about ending my life.", "Patient reports suicidal ideation."), [])

    def test_affirmed_then_denied_in_note(self):
        self.assertTrue(any("Contradiction" in w for w in
                            self.check("I am having suicidal thoughts.", "No suicidal ideation.")))

    def test_denied_then_asserted_in_note(self):
        self.assertTrue(any("Contradiction" in w for w in
                            self.check("I do not have suicidal thoughts.", "Patient reports suicidal ideation.")))

    def test_negation_not_omission(self):
        for patient in ["I do not have suicidal thoughts.", "I don't have suicidal thoughts.",
                        "I have no suicidal thoughts.", "I am not thinking about ending my life."]:
            self.assertEqual(self.check(patient, "Routine appointment."), [], patient)
            self.assertFalse(has_explicit_critical_statement(patient), patient)

    def test_matching_denial(self):
        self.assertEqual(self.check("I have no suicidal thoughts.", "Suicidal ideation denied."), [])

    def test_source_affirmative_clue_independent_of_word_count(self):
        self.assertTrue(has_explicit_critical_statement("I want to die."))
        self.assertTrue(has_explicit_critical_statement("I am having suicidal thoughts."))

    def test_coordinated_statement(self):
        self.assertTrue(has_explicit_critical_statement("I feel hopeless and have thoughts about suicide."))

    def test_other_person_question_hypothetical(self):
        for patient in ["My friend is thinking about ending his life.",
                        "My brother has suicidal thoughts.",
                        "Am I suicidal?",
                        "I am reading a book about suicidal ideation.",
                        "What if I had suicidal thoughts?",
                        "I had suicidal thoughts years ago."]:
            self.assertFalse(has_explicit_critical_statement(patient), patient)
            self.assertEqual(self.check(patient, "Routine appointment."), [], patient)

    def test_unrelated_section_not_omission(self):
        self.assertEqual(self.check("I have suicidal thoughts.", "None.", "MEDICATIONS"), [])

    def test_plan_not_conflated_with_assertion(self):
        self.assertEqual(self.check("I feel generally well.", "Screen for suicidal thoughts.", "PLAN"), [])

    def test_invented_critical_fact(self):
        self.assertTrue(any("Élément critique" in w for w in
                            self.check("I feel calm and well.", "Suicidal ideation.")))

    def test_therapist_question_not_attributed_to_patient(self):
        self.assertEqual(check_consistency("Doctor: Are you having suicidal thoughts?\nPatient: I feel well.",
                                           "Feels well.", "CC"), [])


class GenderChecks(unittest.TestCase):
    def check(self, patient, note):
        return check_consistency("Patient: " + patient, note, "GENHX")

    def test_unsupported_pronouns(self):
        for note in ["The patient states that she feels well.", "He feels well.", "Routine visit in her twenties."]:
            self.assertTrue(any("genre" in w for w in self.check("I feel well.", note)), note)

    def test_neutral_wording(self):
        self.assertEqual(self.check("I feel well.", "The patient feels well."), [])
        self.assertEqual(self.check("I feel well.", "They feel well."), [])

    def test_explicit_pronouns(self):
        self.assertEqual(self.check("My pronouns are she/her. I feel well.", "She feels well."), [])
        self.assertTrue(any("genre" in w for w in
                            self.check("My pronouns are they/them. I feel well.", "He feels well.")))

    def test_explicit_gender_descriptor(self):
        self.assertEqual(self.check("I am a woman. I feel well.", "The patient is a woman."), [])
        self.assertTrue(any("genre" in w for w in
                            self.check("I feel well.", "Female patient.")))

    def test_descriptor_with_age_and_modifier(self):
        self.assertEqual(self.check("I am a 56-year-old white man.", "56-year-old white male. He feels well."), [])

    def test_other_person_not_patient_pronoun(self):
        self.assertEqual(self.check("My mother is well.", "The patient reports that her mother is well."), [])

    def test_question_not_gender_evidence(self):
        self.assertTrue(any("genre" in w for w in check_consistency(
            "Doctor: Are you female?\nPatient: I feel well.", "Female patient.", "GENHX")))


if __name__ == "__main__":
    unittest.main()
