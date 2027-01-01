# Assistant de documentation clinique pour thérapeutes

**Projet de Deep Learning — ENSA Tétouan**

Auteures : Wissal Khalid et Imane El Bouzidi.

## Description

Prototype universitaire d'aide à la documentation clinique destiné aux thérapeutes. Il ne fournit pas de diagnostic : le thérapeute vérifie le dialogue, valide le brouillon de note et reste responsable de toute décision clinique.

Le projet comprend deux modules :

- **Génération d'une section de note clinique** : Flan-T5 produit un brouillon en anglais à partir d'un dialogue et de la section sélectionnée. Des règles de vérification signalent certaines contradictions, omissions, valeurs numériques incohérentes, symptômes non retrouvés et formulations genrées non justifiées. Elles ne vérifient pas exhaustivement les faits.
- **Estimation expérimentale de la détresse** : RoBERTa classe les propos explicitement attribués au patient selon leur ressemblance avec les catégories textuelles du corpus d'origine. Une adaptation expérimentale sur des scénarios fictifs est disponible pour la démonstration. Ce signal ne constitue pas une évaluation de la personne.

L'application Gradio accepte un dialogue écrit ou construit à partir de répliques audio transcrites en anglais par Whisper. Le locuteur est indiqué manuellement par l'utilisateur, pas identifié automatiquement.

## Structure du dépôt

| Chemin | Contenu |
| --- | --- |
| `notebooks/` | Exploration, entraînements, comparaison et évaluations des modèles. |
| `results/` | Scores, historiques, courbes, prédictions, relecture manuelle, identifiants des découpages et nouveaux résultats d’adaptation. |
| `src/` | `consistency.py`, `critical_checks.py` et `risk_inference.py` : vérifications et inférence. Les ébauches de scripts d’entraînement restent vides. |
| `tests/` | Tests unitaires et scénarios fictifs de diagnostic. |
| `eval_risk_dialogues.py` | Évaluation reproductible du classifieur et vérification de sa politique d’entrée. |
| `app.py` | Interface Gradio, transcription, génération, vérifications et classification. |
| `requirements.txt` | Dépendances de l'application. |
| `requirements-notebooks.txt` | Dépendances supplémentaires des notebooks. |
| `README.md` | Documentation du projet. |
| `.gitignore` | Exclusion des données brutes, poids et fichiers temporaires. |
| `LICENSE` | Licence du code (MIT). |

## Installation

L'application a été développée sous Windows. Version de Python documentée : **3.14.3** (indiquée dans le README précédent sur GitHub).

Depuis la racine du projet, installer les dépendances :

```powershell
pip install -r requirements.txt
```

Pour reproduire les expériences dans les notebooks Colab, installer les dépendances supplémentaires si nécessaire :

```bash
pip install -r requirements-notebooks.txt
```

Les versions exactes des bibliothèques utilisées lors des entraînements historiques sur Colab n'ont pas été relevées. Les versions de l'expérience d'adaptation sont consignées dans son rapport JSON. Les versions épinglées dans `requirements.txt` documentent l'environnement de l'application, et non l'intégralité des environnements historiques de Colab.

## Données

Les jeux de données bruts et les poids ne sont pas inclus dans le dépôt. Les fichiers de résultats de la génération de notes contiennent néanmoins des références, prédictions et certains dialogues utilisés pour la relecture manuelle ; il ne faut donc pas assimiler l'absence de jeux bruts à l'absence totale de texte clinique simulé.

- **MTS-Dialog** (Ben Abacha et al.) : utilisé pour l'entraînement, la validation et les jeux de test du module de génération. Licence CC BY indiquée dans les consignes du projet ; version exacte et référence de licence dans le dépôt : **à compléter**.

  ```bash
  git clone https://github.com/abachaa/MTS-Dialog.git
  ```

- **ACI-Bench** (Yim et al.) : utilisé uniquement pour l'exploration et une baseline extractive, pas pour l'entraînement final de Flan-T5. Licence CC BY indiquée dans les consignes du projet ; version exacte et référence de licence dans le dépôt : **à compléter**.

  ```bash
  git clone https://github.com/wyim/aci-bench.git
  ```

- **Jeu de risque** : [gokulan006/risk-analysis-dataset](https://huggingface.co/datasets/gokulan006/risk-analysis-dataset), chargé via la bibliothèque `datasets`. Selon les informations de projet, il fusionne des jeux Kaggle, dont un de tweets ; provenance détaillée et licence **non vérifiées**. Ses étiquettes (0 = risque élevé, 1 = faible, 2 = modéré) désignent des catégories du jeu d'entraînement et ne sont pas des diagnostics cliniques. Les textes du jeu ne sont pas redistribués. `results/risk_split_ids.csv` contient les identifiants de lignes, les étiquettes et les découpages ; `results/risk_test_predictions.csv` contient les identifiants, étiquettes et prédictions, sans textes.

- **ReDSM5** : accès demandé sur Hugging Face, mais non obtenu selon les informations de projet ; il n'est pas utilisé.
- **Adaptation expérimentale :** scénarios anglais fictifs équilibrés par catégorie, validation et test réservé séparés. Le corpus de risque original n'a pas été réutilisé ni réévalué pendant cette adaptation. Les anciens dialogues de diagnostic sont conservés pour la régression.

## Modèles

Les identifiants Hugging Face prévus pour les modèles entraînés du projet sont :

- [wissal2003/clinical-note-flan-t5-base](https://huggingface.co/wissal2003/clinical-note-flan-t5-base) : modèle principal de génération ;
- [wissal2003/clinical-note-flan-t5-small](https://huggingface.co/wissal2003/clinical-note-flan-t5-small) : modèle plus léger de comparaison ;
- [wissal2003/risk-roberta-base](https://huggingface.co/wissal2003/risk-roberta-base) : classifieur expérimental initial ;
- Modèle adapté : checkpoint local `candidate` produit par le notebook d'adaptation ; aucun identifiant Hugging Face public n'est établi.

**Dépôts à passer en public avant le rendu**, uniquement si les droits de redistribution des poids sont vérifiés. Les poids issus du corpus de risque ne doivent pas être publiés tant que ses droits restent incertains. Prévoir un accès privé autorisé pour l'évaluation si nécessaire.

La transcription utilise `openai/whisper-base`.

## Reproduction des expériences

Les notebooks ont été exécutés dans Google Colab. Les notebooks utilisent des dossiers de données, de résultats et de modèles sur Google Drive ; adapter ces emplacements à son propre environnement et activer le GPU pour les entraînements.

Exécuter les notebooks dans l'ordre suivant :

- `01_data_exploration.ipynb` : exploration de MTS-Dialog et ACI-Bench, statistiques, doublons et choix des baselines extractives.
- `02_train_note.ipynb` : préparation des entrées, entraînement et comparaison des variantes Flan-T5, des taux d'apprentissage et des graines sur la validation.
- `02b_retrain_final_models.ipynb` : réentraînement des configurations finales Flan-T5-base et small, sauvegarde des meilleurs checkpoints selon le ROUGE-L de validation.
- `03_results_summary.ipynb` : collecte des historiques, résumé des essais et calcul de la variabilité entre graines, production de courbes.
- `04_test_evaluation.ipynb` : évaluation des modèles finaux de génération sur les jeux de test MTS-Dialog avec ROUGE et BERTScore, sauvegarde des prédictions et export des identifiants du découpage de risque.
- `05_risk_classifier.ipynb` : nettoyage et découpage stratifié du jeu de risque, comparaison des configurations RoBERTa, entraînement final et évaluation contre les baselines TF-IDF et longueur seule.
- `06_risk_domain_adaptation.ipynb` : adaptation de RoBERTa aux textes fictifs, sélection du checkpoint sur validation et comparaison au modèle initial sur un test réservé.

**Point de reproduction** : la dernière cellule du notebook d'évaluation de la note exporte les identifiants du risque à partir de découpages produits par le notebook de classification. Lors d'une reproduction entièrement neuve, exécuter cette dernière cellule après le notebook de risque, une fois les découpages disponibles.

Configurations finales retenues, lues dans les notebooks :

| Module | Modèle | Taux d'apprentissage | Époques prévues | Taille du batch d'entraînement | Graine |
| --- | --- | ---: | ---: | ---: | ---: |
| Note | Flan-T5-base | 3e-4 | 5 | 8 | 42 |
| Risque initial | RoBERTa-base | 5e-5 | 4 | 32 | 42 |
| Adaptation | RoBERTa-base déjà entraîné | 1e-05 | 3 | 8 | 42 |

Le code expérimental d'entraînement n'est pas encore organisé en scripts exécutables dans `src/` : les notebooks demeurent la source de reproduction. Le code de vérification et d'inférence est en revanche modularisé.

Pour l'adaptation, utiliser le secret Colab `HF_TOKEN` (accès en lecture) et laisser les options de réutilisation du corpus d'origine désactivées tant que sa licence n'est pas vérifiée. L'expérience compte **180** textes d'entraînement (variantes comprises), **24** de validation et **36** de test réservé. Le checkpoint de l'époque **1** a été sélectionné sur la validation, jamais sur le test. Source : `results/risk_adaptation/summary_adaptation.json` et notebook d'adaptation. Le notebook sauvegarde le candidat dans Drive sans remplacer les poids originaux.

## Résultats

### Génération de note clinique — MTS-Dialog (test)

ROUGE avec racinisation (`use_stemmer=True`), F-mesures moyennes ; BERTScore : F-mesure moyenne. La baseline extractive reprend le début du dialogue après retrait des étiquettes de locuteur. Les scores sont repris des fichiers JSON du dépôt, sans recalcul ni extrapolation.

| Jeu de test | Modèle | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| mts_test1 | Baseline extractive | 0,2429 | 0,0858 | 0,1774 | 0,8632 |
| mts_test1 | Flan-T5-small | 0,3814 | 0,1727 | 0,3211 | 0,8979 |
| mts_test1 | Flan-T5-base | 0,4237 | 0,1818 | 0,3548 | 0,9048 |
| mts_test2 | Baseline extractive | 0,2298 | 0,07 | 0,1641 | 0,862 |
| mts_test2 | Flan-T5-small | 0,3802 | 0,1612 | 0,3098 | 0,8986 |
| mts_test2 | Flan-T5-base | 0,4193 | 0,1859 | 0,3392 | 0,9043 |

Sources : `results/test_scores_rouge.json`, `results/test_scores_bertscore.json` et `results/baseline_note.json`.

### Baseline extractive — ACI-Bench

Longueur retenue pour la baseline : 200 mots sur MTS-Dialog et 2000 mots sur ACI-Bench.

| Jeu de test | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | ---: | ---: | ---: |
| aci_test1 | 0,3424 | 0,1302 | 0,1939 |
| aci_test2 | 0,3393 | 0,1389 | 0,2015 |
| aci_test3 | 0,3434 | 0,1361 | 0,1982 |

Source : `results/baseline_note.json`. BERTScore sur ACI-Bench : à compléter (aucune valeur disponible). Ces scores ne sont pas une évaluation de Flan-T5 sur ACI-Bench.

### Classifieur initial — test du corpus de risque en ligne

| Modèle | F1 macro | F1 classe élevée (0) | F1 classe faible (1) | F1 classe modérée (2) | F1 moyen classes 0 et 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RoBERTa-base | 0,8118 | 0,72 | 0,93 | 0,786 | 0,7527 |
| TF-IDF + régression logistique | 0,7417 | 0,646 | 0,865 | 0,715 | 0,6802 |
| Longueur seule | 0,5773 | 0,332 | 0,81 | 0,591 | 0,4611 |

| Modèle | Rappel élevée | Rappel faible | Rappel modérée | Précision élevée | Précision faible | Précision modérée |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RoBERTa-base | 0,766 | 0,926 | 0,756 | 0,679 | 0,934 | 0,817 |
| TF-IDF + régression logistique | 0,673 | 0,916 | 0,665 | 0,621 | 0,819 | 0,773 |
| Longueur seule | 0,322 | 0,876 | 0,565 | 0,341 | 0,753 | 0,619 |

Source : `results/risk_test_results.json`. La baseline « longueur seule » utilise le nombre de mots et de caractères, sans le contenu lexical. Son F1 macro vaut 0,5773 ; un signal important est donc exploitable à partir de la longueur seule. Aucun de ces scores ne mesure la validité clinique.

### Adaptation de RoBERTa — test synthétique réservé

| Indicateur | Initial | Adapté |
| --- | --- | --- |
| Classifications correctes | 25/36 | 34/36 |
| Exactitude | 0,6944 | 0,9444 |
| F1 macro | 0,6667 | 0,9444 |
| Rappel — crise | 1,0000 | 1,0000 |
| Rappel — neutre | 0,3333 | 0,9167 |
| Rappel — détresse | 0,7500 | 0,9167 |
| Textes neutres classés détresse/crise | 8 | 1 |

Sources : [summary_adaptation.json](results/risk_adaptation/summary_adaptation.json), champ `synthetic_test`, et [comparison_synthetic_test.csv](results/risk_adaptation/comparison_synthetic_test.csv). Les décimales sont arrondies. Le candidat conserve des erreurs : une négation explicite mal interprétée et un texte de détresse classé neutre. Les textes synthétiques ont été construits après les premiers défauts : ils ne constituent pas une évaluation indépendante. Réévaluation du modèle adapté sur le corpus d'origine : **à compléter**.

### Régression sur les dialogues antérieurs

| Groupe | Initial correct/total | Adapté correct/total | F1 macro initial | F1 macro adapté |
| --- | --- | --- | --- | --- |
| Scénarios de diagnostic | 25/30 | 30/30 | 0,8283 | 1,0000 |
| Premiers scénarios | 2/4 | 3/4 | 0,5000 | 0,7778 |
| Variantes de longueur | 4/6 | 6/6 | 0,5556 | 1,0000 |
| Politique d’entrée (abstention) | 5/5 | 5/5 | — | — |

Sources : [diagnostic_original.json](results/risk_adaptation/diagnostic_original.json) et [diagnostic_adapte.json](results/risk_adaptation/diagnostic_adapte.json). Ces dialogues ont servi au diagnostic des défauts avant adaptation et n’ont pas été réutilisés pour sélectionner le checkpoint. Un scénario de symptômes physiques (`R01`) reste classé à tort en détresse. Le succès sur les variantes de longueur ne démontre pas que le biais a disparu.

### Relecture manuelle des notes

Effectifs de l'onglet `Totaux` du classeur `results/manual_review_20_codee.xlsx`, sur 20 notes. Une note peut comporter plusieurs types d'erreur : les effectifs par catégorie ne sont pas exclusifs.

| Critère | Nombre de notes |
| --- | ---: |
| Genre inversé | 0 |
| Âge ou chiffre faux | 1 |
| Détail inventé | 2 |
| Omission | 11 |
| Contradiction | 4 |
| Autre erreur | 4 |
| Au moins une erreur | 13 |
| Sans erreur relevée | 7 |
| Pas encore codées | 0 |

ROUGE et BERTScore ne garantissent pas la fidélité clinique. Les erreurs relevées manuellement, en particulier les omissions et contradictions, imposent une validation du brouillon par le thérapeute.

### Vérification du logiciel

Le code fourni passe les **68 tests unitaires** (journal : [verification_logic_tests.txt](results/verification_logic_tests.txt)). Ils vérifient les règles de fidélité et la politique d'inférence, pas la précision clinique des modèles. L'interface a été essayée sur des dialogues fictifs : classification, détection de certaines erreurs de note, abstention et transcription audio. Des imperfections de transcription ont été reprises dans le brouillon ; le taux d'erreur de transcription n'a pas été mesuré systématiquement : à compléter.

## Lancer l'application

Les variables d'environnement `NOTE_MODEL_PATH` et `RISK_MODEL_PATH` acceptent le nom d'un dépôt Hugging Face accessible ou le chemin d'un dossier local contenant le modèle et son tokenizer.

Dans PowerShell, depuis la racine du dépôt :

```powershell
$env:NOTE_MODEL_PATH = "wissal2003/clinical-note-flan-t5-base"
$env:RISK_MODEL_PATH = (Resolve-Path ".\models").Path
python app.py
```

Pour la démonstration avec le modèle adapté, les fichiers de `candidate` générés par Colab doivent être placés dans `models/` (ignoré par Git). Pour revenir au modèle initial, utiliser `wissal2003/risk-roberta-base` comme valeur de `RISK_MODEL_PATH`.

Ouvrir [http://127.0.0.1:7860](http://127.0.0.1:7860) ou l'adresse affichée par Gradio. La classification porte uniquement sur les propos balisés `Patient:` ou `Client:` ; elle s'abstient en dessous de 15 mots ou au-dessus de 128 tokens. Ces limites heuristiques ne sont pas validées cliniquement.

Tests unitaires :

```powershell
python -m unittest discover -s tests -v
```

Rejouer le diagnostic sur le modèle adapté local :

```powershell
python eval_risk_dialogues.py --model "./models" --output-dir "./results/diagnostic_risk_candidate"
```

Le chargement des modèles et de Whisper nécessite leurs poids accessibles localement ou sur Hugging Face. Ne pas ajouter de jeton ou de secret au dépôt.

## Limites et éthique

- Les données de documentation clinique sont simulées et en anglais. L'application n'est pas validée sur des patients réels.
- Le classifieur de risque a été entraîné sur des publications en ligne, pas sur des dialogues cliniques représentatifs. Son adaptation à des scénarios fictifs ne prouve pas sa généralisation ni le maintien des performances sur le corpus d'origine. Le biais de longueur est mesuré par la baseline « longueur seule » dans `results/risk_test_results.json`. Les catégories ne sont pas des diagnostics ; les probabilités affichées ne sont pas calibrées et le modèle n'est pas validé cliniquement. Il peut produire des faux positifs et des faux négatifs. Aucun signal, même faible, n'exclut une détresse ou une situation urgente.
- La note générée contient des erreurs factuelles, des omissions, des contradictions et des détails inventés (voir la relecture manuelle). Les vérifications automatiques actuelles ne couvrent pas ces catégories de manière exhaustive et peuvent générer de fausses alertes. L'absence d'alerte ne démontre pas l'exactitude de la note.
- Whisper base peut transcrire incorrectement une réplique (limitée à 30 secondes) ; ces erreurs peuvent se propager à la note et à la classification. Le thérapeute doit vérifier la transcription avant usage.
- Gradio peut conserver une copie temporaire de l'audio dans son cache. Le nettoyage est configuré avec `delete_cache=(60, 60)` : passage chaque minute et suppression des fichiers vieux de plus d'une minute ; ce n'est pas une suppression immédiate ni une garantie générale d'effacement sécurisé.
- Ce prototype ne doit pas servir à une décision clinique autonome. Utiliser des dialogues fictifs pour la démonstration et ne pas saisir de données de patients réels. La validation humaine reste indispensable.

## Usage de l'IA générative

Se référer à la déclaration d'usage de l'IA générative figurant dans le rapport du projet.


[Inventaire des valeurs numériques et de leurs sources](results/sources_chiffres.md).
