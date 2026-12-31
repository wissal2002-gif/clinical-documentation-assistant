# Assistant de documentation clinique pour thérapeutes

**Cours de Deep Learning · ENSA Tétouan**<br>
**Auteures :** Wissal Khalid et Imane El Bouzidi

## Description

Cet outil aide le thérapeute à documenter une séance. Il ne pose pas de diagnostic. **Le thérapeute vérifie et corrige le brouillon, valide la note et prend les décisions cliniques.**

- **Rédaction :** Flan-T5 produit le brouillon d’une section de note clinique à partir d’un dialogue, pas un compte rendu complet.
- **Détresse :** RoBERTa fournit une estimation expérimentale du niveau de détresse exprimé dans le texte.

Si l’entrée est un enregistrement audio en anglais, Whisper base le transcrit avant l’analyse.

## Structure du dépôt

- [notebooks/](notebooks/) : exploration, entraînement et évaluation.
- [results/](results/) : scores, historiques, courbes, prédictions et relecture manuelle.
- [src/](src/) : fichiers Python vides réservés aux futurs scripts.
- [app.py](app.py) : interface Gradio et chargement des modèles.
- [requirements.txt](requirements.txt) : dépendances de l’application.
- [requirements-notebooks.txt](requirements-notebooks.txt) : dépendances des notebooks.
- [LICENSE](LICENSE) et [.gitignore](.gitignore) : licence du projet et exclusions Git.

## Installation

Environnement local : Windows, Python 3.14.3. Depuis la racine du dépôt :

```powershell
pip install -r requirements.txt
```

Le fichier [requirements-notebooks.txt](requirements-notebooks.txt) sert aux expériences. Les notebooks ont été exécutés sur Google Colab ; les versions exactes des bibliothèques utilisées sur Colab n’ont pas été relevées.

## Données

Les jeux de données sources ne sont pas fournis dans le dépôt. Les résultats d’évaluation et les fichiers de relecture sont conservés séparément.

**MTS-Dialog** (Ben Abacha et al., CC BY, version : à compléter) sert à l’entraînement, à la validation et au test du module de rédaction.

```bash
git clone https://github.com/abachaa/MTS-Dialog.git
```

**ACI-Bench** (Yim et al., CC BY, version : à compléter) sert uniquement à l’exploration et à l’évaluation d’une méthode de référence, sans entraînement.

```bash
git clone https://github.com/wyim/aci-bench.git
```

**Jeu de risque.** Le notebook de classification charge le jeu depuis Hugging Face avec la bibliothèque `datasets` :

```python
from datasets import load_dataset

ds = load_dataset("gokulan006/risk-analysis-dataset")
```

**Licence non vérifiée.** Ce corpus fusionne deux jeux Kaggle, dont un de tweets. Les étiquettes (0 = risque élevé, 1 = faible, 2 = modéré) ne sont pas des diagnostics cliniques. Les textes ne sont pas redistribués. [risk_split_ids.csv](results/risk_split_ids.csv) conserve les identifiants, les étiquettes et les découpages ; [risk_test_predictions.csv](results/risk_test_predictions.csv) contient les identifiants, les étiquettes réelles et les prédictions, sans les textes.

**ReDSM5** : l’accès demandé sur Hugging Face n’a pas été obtenu. Ce jeu n’est pas utilisé.

## Modèles

- [wissal2003/clinical-note-flan-t5-base](https://huggingface.co/wissal2003/clinical-note-flan-t5-base)
- [wissal2003/clinical-note-flan-t5-small](https://huggingface.co/wissal2003/clinical-note-flan-t5-small)
- [wissal2003/risk-roberta-base](https://huggingface.co/wissal2003/risk-roberta-base)

**Note :** dépôts à passer en public avant le rendu.

## Reproduction

Exécuter les notebooks dans l’ordre ci-dessous. Monter Google Drive dans Colab et adapter les chemins des données, des modèles et des résultats à son espace de travail. Le code expérimental n’est pas encore organisé en scripts dans [src/](src/).

| Notebook | Travail effectué |
|---|---|
| [01_data_exploration](notebooks/01_data_exploration.ipynb) | Explore les longueurs et les doublons, puis évalue une référence qui reprend le début du dialogue sans les noms des locuteurs. |
| [02_train_note](notebooks/02_train_note.ipynb) | Entraîne Flan-T5 sur MTS-Dialog et compare les taux d’apprentissage, les graines et les tailles de modèle sur la validation. |
| [02b_retrain_final_models](notebooks/02b_retrain_final_models.ipynb) | Réentraîne les variantes retenues et sauvegarde leurs historiques et scores de validation. |
| [03_results_summary](notebooks/03_results_summary.ipynb) | Regroupe les historiques, compare les résultats selon la graine et trace les courbes d’apprentissage. |
| [04_test_evaluation](notebooks/04_test_evaluation.ipynb) | Calcule ROUGE et BERTScore sur les tests MTS-Dialog et tire un échantillon pour la relecture manuelle. |
| [05_risk_classifier](notebooks/05_risk_classifier.ipynb) | Découpe le corpus de risque, entraîne les classifieurs et compare RoBERTa aux références TF-IDF avec régression logistique et longueur seule. |

### Hyperparamètres retenus

| Module | Modèle | Taux d’apprentissage | Époques prévues | Taille de lot | Graine |
|---|---|---:|---:|---:|---:|
| Note | Flan-T5-base | 3e-4 | 5 | 8 | 42 |
| Risque | RoBERTa-base | 5e-5 | 4 | 32 | 42 |

## Résultats

### Rédaction

La référence reprend les 200 premiers mots sur MTS-Dialog et les 2000 premiers sur ACI-Bench. Seule cette référence a été évaluée sur ACI-Bench. Les scores des modèles Flan-T5 correspondent à la graine 42.

| Test | Méthode | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore (F1) |
|---|---|---:|---:|---:|---:|
| mts_test1 | Début du dialogue | 0.2429 | 0.0858 | 0.1774 | 0.8632 |
| mts_test1 | Flan-T5-small | 0.3814 | 0.1727 | 0.3211 | 0.8979 |
| mts_test1 | Flan-T5-base | 0.4237 | 0.1818 | 0.3548 | 0.9048 |
| mts_test2 | Début du dialogue | 0.2298 | 0.07 | 0.1641 | 0.862 |
| mts_test2 | Flan-T5-small | 0.3802 | 0.1612 | 0.3098 | 0.8986 |
| mts_test2 | Flan-T5-base | 0.4193 | 0.1859 | 0.3392 | 0.9043 |
| aci_test1 | Début du dialogue | 0.3424 | 0.1302 | 0.1939 | à compléter |
| aci_test2 | Début du dialogue | 0.3393 | 0.1389 | 0.2015 | à compléter |
| aci_test3 | Début du dialogue | 0.3434 | 0.1361 | 0.1982 | à compléter |

Sources : [baseline_note.json](results/baseline_note.json), [test_scores_rouge.json](results/test_scores_rouge.json) et [test_scores_bertscore.json](results/test_scores_bertscore.json).

### Classification du risque

| Méthode | F1 macro | F1 élevé | F1 faible | F1 modéré | F1 moyen élevé et modéré |
|---|---:|---:|---:|---:|---:|
| roberta-base_lr5e-5 | 0.8118 | 0.72 | 0.93 | 0.786 | 0.7527 |
| tfidf_logreg | 0.7417 | 0.646 | 0.865 | 0.715 | 0.6802 |
| longueur_seule | 0.5773 | 0.332 | 0.81 | 0.591 | 0.4611 |

Source : [risk_test_results.json](results/risk_test_results.json).

### Relecture manuelle

Sur **20 notes** produites par Flan-T5-base sur `mts_test1`, **13 contiennent au moins une erreur** et 7 n’ont aucune erreur relevée. Une même note peut cumuler plusieurs types d’erreurs.

| Type d’erreur | Notes concernées |
|---|---:|
| Omission | 11 |
| Contradiction | 4 |
| Détail inventé | 2 |
| Âge ou chiffre incorrect | 1 |
| Genre inversé | 0 |
| Autre | 4 |

Source : onglet **Totaux** de [manual_review_20_codee.xlsx](results/manual_review_20_codee.xlsx).

## Lancer l’application

Dans PowerShell, chaque variable accepte un identifiant Hugging Face ou le chemin d’un dossier local contenant le modèle et son tokenizer.

```powershell
$env:NOTE_MODEL_PATH = "wissal2003/clinical-note-flan-t5-base"
$env:RISK_MODEL_PATH = "wissal2003/risk-roberta-base"
python app.py
```

Ouvrir [http://127.0.0.1:7860](http://127.0.0.1:7860) ou l’adresse affichée par Gradio si le port par défaut est occupé.

## Limites et éthique

- Les dialogues cliniques sont simulés et en anglais. Les résultats ne démontrent pas que l’outil fonctionne en consultation réelle ou en français.
- Le classifieur de risque a été entraîné sur des publications en ligne, pas sur des entretiens cliniques. **Il n’est pas validé cliniquement.** La longueur seule atteint un F1 macro de 0.5773 : ce biais mesuré montre que la longueur du texte permet déjà de prédire une partie des étiquettes. Ne pas utiliser ce score pour décider d’une prise en charge.
- Les notes générées contiennent des omissions, des contradictions et des détails inventés. Les scores automatiques ne garantissent pas l’exactitude clinique. Comparer chaque brouillon au dialogue avant validation.
- Whisper base peut mal transcrire l’audio. Une erreur de transcription peut se retrouver dans la note ou modifier l’estimation de détresse.
- Gradio peut conserver une copie temporaire de l’audio dans son cache. Le nettoyage s’exécute toutes les 60 secondes et supprime les fichiers de plus de 60 secondes. La suppression intervient donc après une minute, au prochain passage du nettoyage.

## Usage de l’IA générative

Voir la déclaration d’usage de l’IA générative dans le rapport du projet.