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
from src.consistency import check_consistency, extract_patient_text
from src.critical_checks import has_explicit_critical_statement
from src.risk_inference import MIN_PATIENT_WORDS, RISK_LABELS, RISK_MODEL_PATH, predict_risk
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    AutoProcessor,
    T5ForConditionalGeneration,
    WhisperForConditionalGeneration,
)


# ============================ Configuration ============================
# Correspondance des catégories partagée avec le script de test.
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
RISK_DOMAIN_NOTE = (
    "Ce modèle a été entraîné sur des publications en ligne exprimant "
    "un état émotionnel. Il peut classer à tort en détresse un échange centré sur des "
    "symptômes physiques. À interpréter avec prudence."
)

NOTE_MODEL_PATH = os.getenv("NOTE_MODEL_PATH", "wissal2003/clinical-note-flan-t5-base")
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


# ============================ Vérification de la note ============================
def review_note(dialogue: str, note: str, header: str) -> str:
    """Recalcule les alertes sur le brouillon courant, sans relancer les modèles."""
    error = validate_dialogue(dialogue)
    if error:
        return error
    if not isinstance(note, str) or not note.strip():
        return "Aucun brouillon à vérifier."
    if header not in SECTIONS:
        return "Section inconnue."
    warnings = check_consistency(dialogue, note, header)
    if warnings is None:
        return ("⚪ **Vérification limitée :** répliques du patient non identifiées. "
                "Relis le dialogue et le brouillon manuellement.")
    if warnings:
        return ("⚠️ **Points à vérifier dans la note :**\n"
                + "\n".join("- " + w for w in warnings))
    return ("Les vérifications simples ne signalent pas d'incohérence. "
            "**Cela ne garantit pas que la note est exacte : relis-la avant de la valider.**")


# ============================ Signal textuel indépendant ============================
def source_attention(dialogue: str) -> str:
    """Repère quelques déclarations explicites, sans modifier les scores du modèle."""
    patient, found = extract_patient_text(dialogue)
    if found and has_explicit_critical_statement(patient):
        return ("\n\n**Repère textuel distinct de RoBERTa :** une déclaration explicite "
                "liée aux idées suicidaires ou à l'automutilation a été reconnue dans les "
                "propos du patient. Relis son contexte (y compris le moment et les négations). "
                "Ce contrôle limité n'est pas une évaluation clinique.")
    return ""


# ============================ Inférence de la note et du risque ============================
def analyse_dialogue(dialogue: str, header: str):
    """Génère la note, ses vérifications et l'estimation de risque."""
    error = validate_dialogue(dialogue)
    if error:
        return error, "", error, None
    if header not in SECTIONS:
        error = "Erreur : section de note inconnue."
        return error, "", error, None
    source_md = source_attention(dialogue)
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
            prompt, return_tensors="pt", truncation=False
        )
        if note_inputs["input_ids"].shape[-1] > 512:
            message = ("Le dialogue dépasse la limite de tokens du modèle de note. "
                       "Réduis-le à un extrait pertinent ; aucune note n'a été générée.")
            return message, "", "Estimation non effectuée." + source_md, None
        note_inputs = note_inputs.to(DEVICE)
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

        checks_md = review_note(dialogue, note, header)

        prediction = predict_risk(dialogue, RISK_TOKENIZER, RISK_MODEL, DEVICE)
        if prediction.reason is not None:
            reasons = {
                "unattributed": ("Identifie les répliques avec « Patient: » ou « Client: ». "
                                 "Les propos du thérapeute ne sont pas classés."),
                "too_short": ("Le texte du patient est trop court (moins de "
                              + str(MIN_PATIENT_WORDS) + " mots) pour ce protocole. "
                              "Aucune estimation n'est calculée. Seuil heuristique, non validé cliniquement."),
                "too_long": ("Les propos du patient dépassent la limite du modèle. "
                             "Le texte n'a pas été tronqué ni classé."),
                "invalid_scores": "Le classifieur ne renvoie pas les trois scores attendus.",
            }
            return note, checks_md, ("### ⚪ Estimation non effectuée\n"
                                     + reasons.get(prediction.reason, "Résultat indisponible.")
                                     + source_md), None
        assert prediction.scores is not None and prediction.predicted is not None
        predicted = prediction.predicted
        scores = {RISK_LABELS[i]: p for i, p in enumerate(prediction.scores)}
        source = "Analyse basée sur les propos explicitement attribués au patient."
        risk_md = (
            "### " + RISK_ICON[predicted] + " Le texte du patient ressemble à la "
            "catégorie : " + RISK_LABELS[predicted] + "\n"
            + RISK_EXPLANATION[predicted] + "\n\n" + source + "\n\n"
            + RISK_DOMAIN_NOTE + "\n\n"
            "*Il s'agit d'une ressemblance statistique avec des publications en ligne, "
            "pas d'une évaluation de la personne. Elle n'a pas été validée "
            "cliniquement et ne remplace pas l'évaluation du thérapeute.*"
            + source_md
        )
        return note, checks_md, risk_md, scores
    except Exception as error:
        message = f"Erreur pendant l'analyse : {error}"
        return message, "", message + source_md, None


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
        review_button = gr.Button("Revérifier le brouillon courant")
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
        clear_button.click(
            lambda: ("", "Dialogue et résultats effacés.", None, "", "", "", None),
            outputs=[dialogue, status, audio, note_output, checks_output, risk_summary, risk_scores],
        )
        review_button.click(
            review_note, inputs=[dialogue, note_output, section], outputs=checks_output,
        )
        note_output.input(
            review_note, inputs=[dialogue, note_output, section], outputs=checks_output,
        )
        # A changed dialogue or section makes the old note and signal obsolete.
        for field in (dialogue, section):
            field.change(
                lambda: ("", "", "", None),
                outputs=[note_output, checks_output, risk_summary, risk_scores],
            )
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
