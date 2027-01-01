"""Regression examples created for this project, no real patient data."""
import unittest
from src.consistency import check_consistency, extract_patient_text, numbers_in


class ConsistencyTests(unittest.TestCase):
    def warn(self, dialogue, note, header):
        return check_consistency(dialogue, note, header)

    def test_correct_note(self):
        self.assertEqual(self.warn("Patient: I have a cough and chronic pain.", "Cough and chronic pain.", "ROS"), [])

    def test_contradicted_symptom(self):
        self.assertTrue(self.warn("Patient: I have a cough.", "No cough.", "CC"))

    def test_negation_contraction(self):
        self.assertTrue(self.warn("Patient: I don't have a fever.", "Fever is present.", "ROS"))

    def test_matching_negation(self):
        self.assertEqual(self.warn("Patient: I don't have a fever.", "No fever.", "ROS"), [])

    def test_observed_coordinated_negation(self):
        dialogue = ("Doctor: How old are you?\nPatient: I am 42 years old.\n"
                    "Doctor: What brings you here today?\n"
                    "Patient: I have had a cough for three days. I do not have a fever or chest pain.")
        self.assertEqual(self.warn(dialogue, "Cough for three days. No fever or chest pain.", "CC"), [])
        alerts = self.warn(dialogue,
                           "The patient is a 42-year-old female who presents with a three-day history "
                           "of cough and no fever or chest pain.", "CC")
        self.assertEqual(len(alerts), 1)
        self.assertIn("genre", alerts[0])

    def test_denied_second_list_item_affirmed(self):
        alerts = self.warn("Patient: I do not have a fever or chest pain.", "Chest pain.", "ROS")
        self.assertTrue(any("douleur" in w and "nier" in w for w in alerts))

    def test_comma_separated_negation_list(self):
        self.assertEqual(self.warn("Patient: I do not have fever, nausea, dizziness or chest pain.",
                                   "No fever, nausea, dizziness or chest pain.", "ROS"), [])
        for note, symptom in [("Nausea.", "nausée"), ("Chest pain.", "douleur"), ("Dizziness.", "vertiges")]:
            with self.subTest(note=note):
                self.assertTrue(any(symptom in w and "nier" in w for w in
                                    self.warn("Patient: I do not have fever, nausea, dizziness or chest pain.",
                                              note, "ROS")))

    def test_new_affirmative_clause_after_negation(self):
        for dialogue in [
            "Patient: I have no fever and I have chest pain.",
            "Patient: I have no fever, but I have chest pain.",
            "Patient: I have no fever; I have chest pain.",
            "Patient: I have no fever and have chest pain.",
            "Patient: I have no fever, I have chest pain.",
        ]:
            with self.subTest(dialogue=dialogue):
                self.assertEqual(self.warn(dialogue, "Chest pain. No fever.", "ROS"), [])
                self.assertTrue(any("douleur" in w and "nie" in w for w in
                                    self.warn(dialogue, "No chest pain or fever.", "ROS")))

    def test_explicit_positive_after_comma(self):
        for dialogue in ["Patient: No fever, chest pain is present.",
                         "Patient: No fever, chest pain present."]:
            with self.subTest(dialogue=dialogue):
                self.assertEqual(self.warn(dialogue, "Chest pain. No fever.", "ROS"), [])
                self.assertTrue(any("douleur" in w and "nie" in w for w in
                                    self.warn(dialogue, "No chest pain or fever.", "ROS")))

    def test_positive_coordinated_symptoms(self):
        self.assertEqual(self.warn("Patient: I have fever, cough and chest pain.",
                                   "Fever, cough and chest pain.", "ROS"), [])
        self.assertTrue(any("douleur" in w and "nie" in w for w in
                            self.warn("Patient: I have fever, cough and chest pain.", "No chest pain.", "ROS")))

    def test_explicit_negative_after_positive(self):
        self.assertEqual(self.warn("Patient: I have a cough and no fever or chest pain.",
                                   "Cough. No fever or chest pain.", "ROS"), [])
        self.assertTrue(any("douleur" in w and "nier" in w for w in
                            self.warn("Patient: I have a cough and no fever or chest pain.",
                                      "Cough and chest pain.", "ROS")))

    def test_observed_manual_drafts(self):
        dialogue = "Patient: I have had a cough for three days. I do not have a fever or chest pain."
        self.assertEqual(self.warn(dialogue, "Cough for three days.", "CC"), [])
        alerts = self.warn(dialogue, "Cough for eight days with fever.", "CC")
        self.assertEqual(len(alerts), 2)
        self.assertTrue(any("fièvre" in w for w in alerts))
        self.assertTrue(any("8" in w for w in alerts))
        self.assertTrue(any("vomissements" in w and "non retrouvée" in w for w in
                            self.warn(dialogue, "Cough for three days with vomiting.", "CC")))

    def test_chronic_pain_omission(self):
        self.assertTrue(any("omission" in warning.lower() for warning in
                        self.warn("Patient: I have chronic pain from an injury.", "History of injury.", "PASTMEDICALHX")))

    def test_chronic_pain_variants_omitted(self):
        for phrase in ["chronic back pain", "chronic lower back pain", "chronic knee pain",
                       "long-standing neck pain", "long-term pain"]:
            with self.subTest(phrase=phrase):
                alerts = self.warn(f"Patient: I have {phrase} after an injury.",
                                   "History of injury.", "PASTMEDICALHX")
                self.assertTrue(any("omission" in w and "douleur chronique" in w for w in alerts))

    def test_chronic_pain_variants_retained(self):
        self.assertEqual(self.warn("Patient: I have chronic pain in my back following an old injury.",
                                   "History of chronic back pain after an injury.", "PASTMEDICALHX"), [])
        self.assertEqual(self.warn("Patient: I have chronic lower back pain.",
                                   "Long-standing back pain.", "PASTMEDICALHX"), [])

    def test_chronic_qualifier_missing(self):
        self.assertTrue(any("caractère chronique" in w for w in
                            self.warn("Patient: I have chronic back pain.", "Back pain.", "PASTMEDICALHX")))

    def test_chronic_negated_or_other_person_not_omission(self):
        for dialogue in ["Patient: I do not have chronic back pain.",
                         "Patient: I have no fever or chronic back pain.",
                         "Patient: My father has chronic back pain."]:
            with self.subTest(dialogue=dialogue):
                self.assertEqual(self.warn(dialogue, "No relevant history recorded.", "PASTMEDICALHX"), [])

    def test_chronic_pain_specific_contradiction(self):
        self.assertTrue(any("douleur chronique" in w and "nie" in w for w in
                            self.warn("Patient: I have chronic back pain.",
                                      "No chronic pain. Acute knee pain.", "PASTMEDICALHX")))

    def test_health_overstatement_observed(self):
        for draft in ["The patient is healthy.", "The patient is otherwise healthy.",
                      "The patient is in excellent health."]:
            with self.subTest(draft=draft):
                alerts = self.warn("Doctor: How are you?\nPatient: I feel fine.", draft, "GENHX")
                self.assertTrue(any("État de santé général" in w for w in alerts))

    def test_health_explicitly_supported(self):
        self.assertEqual(self.warn("Patient: I am generally healthy.", "The patient is healthy.", "GENHX"), [])
        self.assertEqual(self.warn("Doctor: The patient is in good health.\nPatient: Thank you.",
                                   "The patient is healthy.", "GENHX"), [])

    def test_health_question_or_healthy_diet_not_support(self):
        for source in ["Doctor: Is the patient healthy?\nPatient: I feel fine.",
                       "Patient: I eat a healthy diet.", "Patient: I am not healthy.",
                       "Patient: My brother is healthy."]:
            with self.subTest(source=source):
                self.assertTrue(any("État de santé général" in w for w in
                                    self.warn(source, "The patient is healthy.", "GENHX")))

    def test_health_subjective_report_and_plan_not_overstatement(self):
        self.assertEqual(self.warn("Patient: I feel fine.", "The patient reports feeling fine.", "GENHX"), [])
        self.assertEqual(self.warn("Patient: I eat a healthy diet.", "Healthy diet.", "GENHX"), [])
        self.assertEqual(self.warn("Patient: I feel fine.", "Discuss a healthy lifestyle.", "PLAN"), [])

    def test_other_section_not_omission(self):
        self.assertEqual(self.warn("Patient: I have chronic pain.", "No medications.", "MEDICATIONS"), [])

    def test_chief_complaint_not_systematic_omissions(self):
        self.assertEqual(self.warn("Patient: I came for a headache. I also have a cough.", "Headache.", "CC"), [])

    def test_medication_none_contradiction(self):
        self.assertTrue(any("traitement" in warning for warning in
                        self.warn("Patient: I take Amoxil and Aldex.", "None.", "MEDICATIONS")))

    def test_medication_exception_to_none(self):
        self.assertTrue(any("traitement" in warning for warning in
                        self.warn("Doctor: What medications do you take?\nPatient: None, except the Amoxil and Aldex.", "None.", "MEDICATIONS")))

    def test_non_medication_not_flagged(self):
        self.assertEqual(self.warn("Patient: I take a walk every day.", "None.", "MEDICATIONS"), [])

    def test_no_medication_correct(self):
        self.assertEqual(self.warn("Patient: I do not take any medication.", "None.", "MEDICATIONS"), [])
        self.assertEqual(self.warn("Patient: I take no medications.", "None.", "MEDICATIONS"), [])

    def test_unmentioned_symptom(self):
        self.assertTrue(any("non retrouvée" in warning for warning in
                        self.warn("Patient: I have a cough.", "Cough and fever.", "CC")))

    def test_question_answer_not_false_unsupported_symptom(self):
        self.assertEqual(self.warn("Doctor: Do you have a cough?\nPatient: Yes.", "Cough.", "CC"), [])

    def test_plan_not_conflated_with_dialogue(self):
        self.assertEqual(self.warn("Patient: I have a cough.", "Monitor fever.", "PLAN"), [])

    def test_age_changed(self):
        self.assertTrue(self.warn("Patient: I am 25 years old.", "52-year-old patient.", "GENHX"))

    def test_swapped_age_and_weight(self):
        warnings = self.warn("Patient: I am 40 years old and weigh 70 kg.", "70-year-old patient weighing 40 kg.", "GENHX")
        self.assertTrue(any("Âge" in warning for warning in warnings))
        self.assertTrue(any("Poids" in warning for warning in warnings))

    def test_spoken_year(self):
        self.assertIn("1998", numbers_in("nineteen ninety-eight"))
        self.assertEqual(self.warn("Patient: The injury occurred in nineteen ninety-eight.", "Injury in 1998.", "PASTMEDICALHX"), [])

    def test_spoken_decade(self):
        warnings = self.warn("Patient: This began in my twenties.", "Symptoms in her 20s.", "GENHX")
        # V2 still accepts the written decade, while independently checking
        # the unsupported gendered pronoun in the historical example.
        self.assertFalse(any("Chiffres" in warning for warning in warnings))
        self.assertTrue(any("genre" in warning for warning in warnings))

    def test_possible_family_attribution(self):
        self.assertTrue(any("Attribution" in warning for warning in
                        self.warn("Patient: My father has a cough. I am well.", "The patient has a cough.", "CC")))

    def test_family_history_not_patient_omission(self):
        self.assertEqual(self.warn("Patient: My father has a cough. I have a headache.", "Headache.", "ROS"), [])

    def test_unattributed_dialogue_is_not_verified(self):
        self.assertIsNone(self.warn("My foot hurts.", "Foot pain.", "CC"))


class PatientExtractionTests(unittest.TestCase):
    def test_multiline(self):
        text, found = extract_patient_text("Doctor: Question?\nPatient: First sentence.\nMore information.\nDoctor: Next question?")
        self.assertEqual((text, found), ("First sentence. More information.", True))

    def test_client_label_case_insensitive(self):
        self.assertEqual(extract_patient_text("Therapist: Question?\ncLiEnT: Answer."), ("Answer.", True))

    def test_unmarked_or_empty_patient(self):
        for dialogue in ["No speaker label.", "Doctor: Question?\nPatient:", "Doctor: Question?"]:
            self.assertEqual(extract_patient_text(dialogue), ("", False))

    def test_unknown_speaker_not_added(self):
        self.assertEqual(extract_patient_text("Patient: Answer.\nObserver: A remark."), ("Answer.", True))


if __name__ == "__main__":
    unittest.main()
