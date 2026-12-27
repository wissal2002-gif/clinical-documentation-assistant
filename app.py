"""Assistant de documentation clinique (outil d'aide, pas de diagnostic)."""

# ============================ Importations ============================
import math
import os
import re
from typing import Any

import gradio as gr
import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    AutoProcessor,
    T5ForConditionalGeneration,
    WhisperForConditionalGeneration,
)


# ============================ Configuration ============================
# Correspondance issue de la carte du jeu gokulan006/risk-analysis-dataset :
# 0 = risque élevé, 1 = risque faible, 2 = risque modéré. Les libellés affichés
# décrivent la catégorie d'entraînement.
RISK_LABELS = {
    0: "Signal de crise possible",
    1: "Aucun signal de détresse marqué",
    2: "Détresse psychologique possible",
}
RISK_ICON = {0: "🔴", 1: "🟢", 2: "🟠"}
RISK_EXPLANATION = {
    0: "Dans les données d'entraînement, cette catégorie regroupe des textes évoquant "
       "explicitement des idées suicidaires, un plan, une intention d'automutilation "
       "ou une crise immédiate.",
    1: "Dans les données d'entraînement, cette catégorie regroupe des discussions "
       "générales ou neutres, sans détresse marquée.",
    2: "Dans les données d'entraînement, cette catégorie regroupe des textes évoquant "
       "dépression, anxiété, détresse ou stress, sans intention suicidaire explicite.",
}
MIN_PATIENT_WORDS = 15
RISK_DOMAIN_NOTE = (
    "Ce modèle a été entraîné sur des publications en ligne exprimant "
    "un état émotionnel. Il peut classer à tort en détresse un échange centré sur des "
    "symptômes physiques. À interpréter avec prudence."
)

NOTE_MODEL_PATH = os.getenv("NOTE_MODEL_PATH", "wissal2003/clinical-note-flan-t5-base")
RISK_MODEL_PATH = os.getenv("RISK_MODEL_PATH", "wissal2003/risk-roberta-base")
WHISPER_MODEL_PATH = "openai/whisper-base"
WHISPER_SAMPLE_RATE = 16000

SECTIONS = [
    "GENHX",
    "FAM/SOCHX",
    "PASTMEDICALHX",
    "CC",
    "PASTSURGICAL",
    "ALLERGY",
    "ROS",
    "MEDICATIONS",
    "ASSESSMENT",
    "EXAM",
    "DIAGNOSIS",
    "PLAN",
]
MAX_DIALOGUE_CHARS = 4000
MAX_AUDIO_SECONDS = 30


# ============================ État des modèles ============================
# Les modèles sont chargés une seule fois au démarrage, sur le GPU disponible
# ou sur le CPU. Aucun modèle n'est chargé dans un callback utilisateur.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NOTE_MODEL: T5ForConditionalGeneration | None = None
NOTE_TOKENIZER: AutoTokenizer | None = None
RISK_MODEL: Any | None = None
RISK_TOKENIZER: AutoTokenizer | None = None
WHISPER_MODEL: WhisperForConditionalGeneration | None = None
WHISPER_PROCESSOR: AutoProcessor | None = None


# ============================ Validation ============================
def validate_dialogue(dialogue: str) -> str | None:
    """Retourne un message clair si le dialogue ne respecte pas les limites."""
    if not isinstance(dialogue, str) or not dialogue.strip():
        return "Erreur : le dialogue est vide."
    if len(dialogue) > MAX_DIALOGUE_CHARS:
        return f"Erreur : le dialogue dépasse {MAX_DIALOGUE_CHARS} caractères."
    if any(ord(char) < 32 and char not in "\n\r\t" for char in dialogue):
        return "Erreur : le dialogue contient des caractères de contrôle non autorisés."
    return None


# ============================ Transcription audio ============================
def transcribe_audio(audio: Any) -> str:
    """Transcrit un tableau audio Gradio sans créer de fichier temporaire."""
    if audio is None:
        raise ValueError(
            "Erreur : aucun audio. Enregistre, clique sur Stop, attends la durée affichée, "
            "puis choisis qui a parlé."
        )
    if not isinstance(audio, (tuple, list)) or len(audio) != 2:
        raise ValueError("Erreur : format audio invalide.")

    sample_rate, samples = audio
    if sample_rate is None or not isinstance(sample_rate, (int, float)) or sample_rate <= 0:
        raise ValueError("Erreur : fréquence d'échantillonnage audio invalide.")
    samples = np.asarray(samples)
    if samples.size == 0:
        raise ValueError("Erreur : l'audio est vide.")
    if samples.ndim > 2:
        raise ValueError("Erreur : format audio invalide.")
    if not np.isfinite(samples).all():
        raise ValueError("Erreur : l'audio contient des valeurs invalides.")
    if len(samples) / float(sample_rate) > MAX_AUDIO_SECONDS:
        raise ValueError(
            "Erreur : la réplique dépasse 30 secondes. Enregistre chaque réplique séparément."
        )

    # Le type numpy de Gradio évite le passage par un fichier audio et donc
    # toute copie persistante ; le tableau reste uniquement en mémoire.
    if np.issubdtype(samples.dtype, np.integer):
        samples = samples.astype(np.float32) / (np.iinfo(samples.dtype).max + 1)
    else:
        samples = samples.astype(np.float32, copy=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if samples.size == 0 or np.max(np.abs(samples)) < 1e-4:
        raise ValueError("Erreur : l'audio est silencieux. Vérifie le micro.")
    original_sample_rate = int(sample_rate)
    if original_sample_rate != WHISPER_SAMPLE_RATE:
        divisor = math.gcd(original_sample_rate, WHISPER_SAMPLE_RATE)
        up = WHISPER_SAMPLE_RATE // divisor
        down = original_sample_rate // divisor
        samples = resample_poly(samples, up, down).astype(np.float32, copy=False)
    assert WHISPER_PROCESSOR is not None and WHISPER_MODEL is not None
    inputs = WHISPER_PROCESSOR(
        samples,
        sampling_rate=WHISPER_SAMPLE_RATE,
        return_tensors="pt",
    )
    input_features = inputs.input_features.to(DEVICE)
    with torch.inference_mode():
        predicted_ids = WHISPER_MODEL.generate(
            input_features,
            language="en",
            task="transcribe",
        )
    text = WHISPER_PROCESSOR.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
    if not text:
        raise ValueError("Erreur : aucune parole n'a pu être transcrite.")
    return text


# ============================ Gestion du dialogue ============================
def append_transcription(audio: Any, dialogue: str, speaker: str) -> tuple[str, str]:
    """Ajoute une transcription sur une ligne avec le locuteur indiqué."""
    current = dialogue if isinstance(dialogue, str) else ""
    validation_error = validate_dialogue(current) if current else None
    if validation_error and current:
        return current, validation_error
    try:
        transcription = transcribe_audio(audio)
    except Exception as error:
        import traceback
        traceback.print_exc()
        return current, str(error)
    new_line = f"{speaker}: {transcription}"
    updated = f"{current.rstrip()}\n{new_line}" if current.strip() else new_line
    if len(updated) > MAX_DIALOGUE_CHARS:
        return current, f"Erreur : le dialogue dépasserait {MAX_DIALOGUE_CHARS} caractères."
    return updated, "Transcription ajoutée au dialogue."


def add_reply(audio_value: Any, dialogue_value: str, speaker: str) -> tuple[str, str, Any]:
    """Ajoute une réplique et efface l'audio après une transcription réussie."""
    updated_dialogue, status_message = append_transcription(
        audio_value, dialogue_value, speaker
    )
    if status_message.startswith("Transcription"):
        return updated_dialogue, status_message, gr.update(value=None)
    return updated_dialogue, status_message, gr.update()


def undo_last_reply(dialogue: str) -> tuple[str, str]:
    """Supprime la dernière réplique du dialogue éditable."""
    if not isinstance(dialogue, str) or not dialogue.strip():
        return "", "Le dialogue est déjà vide."
    lines = dialogue.rstrip().splitlines()
    lines.pop()
    return "\n".join(lines), "Dernière réplique annulée."


# ============================ Vérifications du dialogue ============================
def extract_patient_text(dialogue: str) -> tuple[str, bool]:
    """Retourne les répliques du patient, et si au moins une a été trouvée."""
    patient = []
    for line in dialogue.splitlines():
        line = line.strip()
        if line.lower().startswith("patient:"):
            reply = line[len("Patient:"):].strip()
            if reply:
                patient.append(reply)
    if patient:
        return " ".join(patient), True
    return dialogue, False


SYMPTOM_STEMS = [
    "nause", "fever", "headache", "cough", "vomit", "dizz", "chill",
    "rash", "fatigue", "tired", "pain", "breath", "diarrhea", "sleep",
    "appetite", "swelling", "bleeding", "allerg",
]
NEGATIONS = ("no", "not", "never", "denies", "denied", "without", "none", "nor")
CLAUSE_SPLIT = re.compile(
    r"[.;,!?:\n]|\bbut\b|\bhowever\b|\balthough\b", re.IGNORECASE
)
UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def _mentions(text: str, stem: str) -> tuple[bool, bool]:
    """Indique si un symptôme est affirmé et/ou nié dans le texte (règle simple)."""
    affirmed = denied = False
    for clause in CLAUSE_SPLIT.split(text.lower()):
        words = re.findall(r"[a-z']+", clause)
        for i, word in enumerate(words):
            if word.startswith(stem):
                if any(w in NEGATIONS for w in words[max(0, i - 4):i]):
                    denied = True
                else:
                    affirmed = True
    return affirmed, denied


def numbers_in(text: str) -> set:
    """Chiffres du texte, en convertissant les nombres écrits en lettres."""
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
        i += 1
    return found


def check_consistency(dialogue: str, note: str) -> list:
    """Vérifications automatiques simples entre propos du patient et note."""
    patient_text, _ = extract_patient_text(dialogue)
    warnings = []
    for stem in SYMPTOM_STEMS:
        p_aff, p_den = _mentions(patient_text, stem)
        n_aff, n_den = _mentions(note, stem)
        if p_aff and not p_den and n_den and not n_aff:
            warnings.append(
                f"Le patient semble mentionner « {stem}… », mais la note le nie."
            )
        if p_den and not p_aff and n_aff and not n_den:
            warnings.append(
                f"Le patient semble nier « {stem}… », mais la note l'affirme."
            )
    unknown = numbers_in(note) - numbers_in(dialogue)
    if unknown:
        warnings.append(
            "Chiffres de la note absents du dialogue : "
            + ", ".join(sorted(unknown)) + " (à vérifier)."
        )
    return warnings


# ============================ Inférence de la note et du risque ============================
def analyse_dialogue(dialogue: str, header: str):
    """Génère la note, ses vérifications et l'estimation de risque."""
    error = validate_dialogue(dialogue)
    if error:
        return error, "", error, None
    if header not in SECTIONS:
        error = "Erreur : section de note inconnue."
        return error, "", error, None
    try:
        assert NOTE_MODEL is not None and NOTE_TOKENIZER is not None
        assert RISK_MODEL is not None and RISK_TOKENIZER is not None

        prompt = (
            "Summarize this doctor-patient dialogue as the clinical note section "
            + header
            + ": "
            + dialogue
        )
        note_inputs = NOTE_TOKENIZER(
            prompt, return_tensors="pt", truncation=True, max_length=512
        ).to(DEVICE)
        with torch.inference_mode():
            note_ids = NOTE_MODEL.generate(
                **note_inputs,
                num_beams=4,
                no_repeat_ngram_size=3,
                max_new_tokens=256,
            )
        note = NOTE_TOKENIZER.decode(note_ids[0], skip_special_tokens=True).strip()
        if not note:
            note = "Aucune section n'a pu être générée."

        warnings = check_consistency(dialogue, note)
        if warnings:
            checks_md = (
                "⚠️ **Points à vérifier dans la note :**\n"
                + "\n".join("- " + w for w in warnings)
            )
        else:
            checks_md = (
                "✅ Les vérifications automatiques simples ne détectent aucune "
                "incohérence. **Cela ne garantit pas que la note est exacte : "
                "relis-la avant de la valider.**"
            )

        patient_text, only_patient = extract_patient_text(dialogue)
        n_words = len(patient_text.split())
        if n_words < MIN_PATIENT_WORDS:
            risk_md = (
                "### ⚪ Estimation non effectuée\n"
                "Le texte du patient est trop court (moins de "
                + str(MIN_PATIENT_WORDS)
                + " mots) pour que l'estimation soit fiable. Elle n'est donc pas calculée.\n\n"
                "*Seuil de 15 mots : choix heuristique issu d'observations sur des consultations "
                "simulées.*"
            )
            return note, checks_md, risk_md, None
        # Le risque est calculé sur les 128 premiers tokens des répliques du patient.
        risk_inputs = RISK_TOKENIZER(
            patient_text, return_tensors="pt", truncation=True, max_length=128
        ).to(DEVICE)
        with torch.inference_mode():
            logits = RISK_MODEL(**risk_inputs).logits[0]
            probabilities = torch.softmax(logits, dim=-1).detach().cpu().tolist()
        if len(probabilities) != 3:
            return note, checks_md, "Erreur : le modèle de risque ne renvoie pas 3 classes.", None

        predicted = int(np.argmax(probabilities))
        scores = {RISK_LABELS[i]: float(p) for i, p in enumerate(probabilities)}
        if only_patient:
            source = "Analyse basée sur les propos du patient."
        else:
            source = ("⚠️ Aucune ligne « Patient: » trouvée : le dialogue complet a "
                      "été analysé, ce qui rend l'estimation moins fiable.")
        risk_md = (
            "### " + RISK_ICON[predicted] + " Le texte du patient ressemble à la "
            "catégorie : " + RISK_LABELS[predicted] + "\n"
            + RISK_EXPLANATION[predicted] + "\n\n" + source + "\n\n"
            + RISK_DOMAIN_NOTE + "\n\n"
            "*Il s'agit d'une ressemblance statistique avec des publications en ligne, "
            "pas d'une évaluation de la personne. Elle n'a pas été validée "
            "cliniquement et ne remplace pas l'évaluation du thérapeute.*"
        )
        return note, checks_md, risk_md, scores
    except Exception as error:
        message = f"Erreur pendant l'analyse : {error}"
        return message, "", message, None


# ============================ Chargement au démarrage ============================
def load_models() -> None:
    """Charge tous les modèles et tokenizers une seule fois avant l'interface."""
    global NOTE_MODEL, NOTE_TOKENIZER, RISK_MODEL, RISK_TOKENIZER
    global WHISPER_MODEL, WHISPER_PROCESSOR
    NOTE_TOKENIZER = AutoTokenizer.from_pretrained(NOTE_MODEL_PATH)
    NOTE_MODEL = T5ForConditionalGeneration.from_pretrained(NOTE_MODEL_PATH).to(DEVICE)
    NOTE_MODEL.eval()
    RISK_TOKENIZER = AutoTokenizer.from_pretrained(RISK_MODEL_PATH)
    RISK_MODEL = AutoModelForSequenceClassification.from_pretrained(RISK_MODEL_PATH).to(DEVICE)
    RISK_MODEL.eval()
    WHISPER_PROCESSOR = AutoProcessor.from_pretrained(WHISPER_MODEL_PATH)
    WHISPER_MODEL = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL_PATH).to(DEVICE)
    WHISPER_MODEL.eval()


# ============================ Construction de l'interface ============================
def build_interface() -> gr.Blocks:
    """Construit l'interface Gradio sans activer de stockage de conversation."""
    with gr.Blocks(
        title="Assistant de documentation clinique",
        analytics_enabled=False,
        # Nettoie le cache de fichiers Gradio toutes les minutes ; l'audio
        # transcrit par ce code reste de toute façon un tableau numpy en RAM.
        delete_cache=(60, 60),
    ) as interface:
        gr.Markdown(
            "**Outil d'aide à la documentation, pas un diagnostic. "
            "Le thérapeute valide et décide.**"
        )
        with gr.Row():
            audio = gr.Audio(sources=["microphone"], type="numpy", label="Audio")
            with gr.Column():
                therapist_button = gr.Button("Le thérapeute a parlé")
                patient_button = gr.Button("Le patient a parlé")
        dialogue = gr.Textbox(label="Dialogue", lines=12, max_lines=20)
        with gr.Row():
            undo_button = gr.Button("Annuler la dernière réplique")
            clear_button = gr.Button("Tout effacer")
        status = gr.Markdown()
        section = gr.Dropdown(SECTIONS, value=SECTIONS[0], label="Section de la note")
        analyse_button = gr.Button("Analyser", variant="primary")
        note_output = gr.Textbox(
            label="Brouillon de la section de note (modifiable, à valider par le thérapeute)",
            lines=8,
            interactive=True,
        )
        checks_output = gr.Markdown()
        with gr.Accordion(
            "Signal d'attention (expérimental, non validé cliniquement)",
            open=False,
        ):
            risk_summary = gr.Markdown()
            risk_scores = gr.Label(
                label="Ressemblance avec chaque catégorie (non calibrée)",
                num_top_classes=3,
            )

        # Les callbacks ne reçoivent et ne renvoient que des valeurs en mémoire.
        therapist_button.click(
            lambda audio_value, dialogue_value: add_reply(
                audio_value, dialogue_value, "Doctor"
            ),
            inputs=[audio, dialogue],
            outputs=[dialogue, status, audio],
        )
        patient_button.click(
            lambda audio_value, dialogue_value: add_reply(
                audio_value, dialogue_value, "Patient"
            ),
            inputs=[audio, dialogue],
            outputs=[dialogue, status, audio],
        )
        undo_button.click(undo_last_reply, inputs=dialogue, outputs=[dialogue, status])
        clear_button.click(lambda: ("", "Dialogue effacé."), outputs=[dialogue, status])
        analyse_button.click(
            analyse_dialogue,
            inputs=[dialogue, section],
            outputs=[note_output, checks_output, risk_summary, risk_scores],
        )
    return interface


# ============================ Point d'entrée ============================
if __name__ == "__main__":
    # Audio(type="numpy") remet directement un tableau en mémoire au callback.
    # Gradio peut utiliser un fichier transitoire interne lors de l'upload ;
    # delete_cache=(60, 60) supprime les éléments de son cache de plus d'une
    # minute. Aucun fichier utilisateur n'est créé par cette application. Si ffmpeg devient
    # nécessaire avec une autre configuration Windows : installer ffmpeg
    # (par exemple via winget install Gyan.FFmpeg), puis relancer python app.py.
    try:
        load_models()
        build_interface().launch()
    except Exception as error:
        # Message lisible en cas d'erreur de configuration ou de chargement,
        # sans exposer de secret ni écrire de journal ou de donnée utilisateur.
        raise SystemExit(f"Impossible de démarrer l'application : {error}") from error
