# Inventaire des valeurs numériques du README

Les scores historiques sont vérifiés contre les fichiers du dépôt. Les nouveaux rapports sont les résultats transmis après les exécutions, inclus dans le paquet. Les décimales d'adaptation/régression sont arrondies à quatre décimales ; les numérateurs des classifications correctes sur le test réservé sont les sommes des diagonales des matrices de confusion.

| Valeurs / identifiants | Source |
| --- | --- |
| Python 3.14.3 et adresse 127.0.0.1:7860 | README.md précédent sur GitHub (blob 6443c841008c9fdd5b300eee9b491c720b61f3b1). |
| Flan-T5, ReDSM5, gokulan006, wissal2003 et les identifiants HF | README précédent, notebooks, app.py et src/risk_inference.py ; ce sont des noms, pas des mesures. |
| Classes 0, 1, 2 | notebooks/05_risk_classifier.ipynb, src/risk_inference.py et results/risk_adaptation/summary_adaptation.json (labels). |
| 01, 02, 02b, 03, 04, 05, 06 | Noms des notebooks présents dans le dépôt et le paquet. |
| 3e-4, 5, 8, 42 | notebooks/02b_retrain_final_models.ipynb, train_run et jobs. |
| 5e-5, 4, 32, 42 | notebooks/05_risk_classifier.ipynb, run et appel final. |
| 1e-05, 3, 8, 42; 180, 24, 36; époque 1 | results/risk_adaptation/summary_adaptation.json (hyperparameters, seed, counts, selected_epoch). |
| 200 et 2000 mots | results/baseline_note.json, params.N_MTS / params.N_ACI. |
| ROUGE-1, ROUGE-2, BERTScore F1 et indices test1, test2, test3 | Noms des métriques et clés de results/test_scores_rouge.json, results/test_scores_bertscore.json et results/baseline_note.json. |
| 20 notes | results/manual_review_20_codee.xlsx, onglet Totaux. |
| 68 tests | results/verification_logic_tests.txt, journal d'exécution du paquet. |
| 15 mots et 128 tokens | src/risk_inference.py, MIN_PATIENT_WORDS et MAX_RISK_TOKENS. |
| 30 secondes, 60 et 60 secondes | app.py, MAX_AUDIO_SECONDS et delete_cache=(60, 60). |
| R01 | results/risk_adaptation/diagnostic_adapte.json et tests/risk_dialogue_cases.json ; identifiant du scénario physique restant erroné. |

## Rédaction MTS-Dialog

| Test | Modèle | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Fichiers sous results/ |
| --- | --- | --- | --- | --- | --- | --- |
| mts_test1 | Baseline extractive | 0,2429 | 0,0858 | 0,1774 | 0,8632 | baseline_note.json ; test_scores_bertscore.json |
| mts_test1 | Flan-T5-small | 0,3814 | 0,1727 | 0,3211 | 0,8979 | test_scores_rouge.json ; test_scores_bertscore.json |
| mts_test1 | Flan-T5-base | 0,4237 | 0,1818 | 0,3548 | 0,9048 | test_scores_rouge.json ; test_scores_bertscore.json |
| mts_test2 | Baseline extractive | 0,2298 | 0,07 | 0,1641 | 0,862 | baseline_note.json ; test_scores_bertscore.json |
| mts_test2 | Flan-T5-small | 0,3802 | 0,1612 | 0,3098 | 0,8986 | test_scores_rouge.json ; test_scores_bertscore.json |
| mts_test2 | Flan-T5-base | 0,4193 | 0,1859 | 0,3392 | 0,9043 | test_scores_rouge.json ; test_scores_bertscore.json |

Clés : small_seed42|mts_test1, base_seed42|mts_test1 et leurs équivalents sur mts_test2 ; baseline|mts_test1 et baseline|mts_test2 pour BERTScore.

## ACI-Bench — results/baseline_note.json

| Test | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| aci_test1 | 0,3424 | 0,1302 | 0,1939 |
| aci_test2 | 0,3393 | 0,1389 | 0,2015 |
| aci_test3 | 0,3434 | 0,1361 | 0,1982 |

## Risque initial — results/risk_test_results.json

| Modèle | F1 macro | F1 élevé | F1 faible | F1 modéré | F1 moyen élevé/modéré |
| --- | --- | --- | --- | --- | --- |
| RoBERTa-base | 0,8118 | 0,72 | 0,93 | 0,786 | 0,7527 |
| TF-IDF + régression logistique | 0,7417 | 0,646 | 0,865 | 0,715 | 0,6802 |
| Longueur seule | 0,5773 | 0,332 | 0,81 | 0,591 | 0,4611 |

| Modèle | Rappel élevé | Rappel faible | Rappel modéré | Précision élevée | Précision faible | Précision modérée |
| --- | --- | --- | --- | --- | --- | --- |
| RoBERTa-base | 0,766 | 0,926 | 0,756 | 0,679 | 0,934 | 0,817 |
| TF-IDF + régression logistique | 0,673 | 0,916 | 0,665 | 0,621 | 0,819 | 0,773 |
| Longueur seule | 0,322 | 0,876 | 0,565 | 0,341 | 0,753 | 0,619 |

Clés : roberta-base_lr5e-5, tfidf_logreg, longueur_seule.

## Relecture — results/manual_review_20_codee.xlsx (Totaux)

| Critère | Nombre de notes |
| --- | --- |
| Genre inversé | 0 |
| Âge ou chiffre faux | 1 |
| Détail inventé | 2 |
| Omission | 11 |
| Contradiction | 4 |
| Autre erreur | 4 |
| Au moins une erreur | 13 |
| Sans erreur relevée | 7 |
| Pas encore codées | 0 |

## Adaptation — results/risk_adaptation/summary_adaptation.json

| Indicateur | Initial | Adapté |
| --- | --- | --- |
| Classifications correctes | 25/36 | 34/36 |
| Exactitude | 0,6944 | 0,9444 |
| F1 macro | 0,6667 | 0,9444 |
| Rappel — crise | 1,0000 | 1,0000 |
| Rappel — neutre | 0,3333 | 0,9167 |
| Rappel — détresse | 0,7500 | 0,9167 |
| Textes neutres classés détresse/crise | 8 | 1 |

Champs synthetic_test.original et synthetic_test.adapted, avec les prédictions dans comparison_synthetic_test.csv.

## Régression — results/risk_adaptation/diagnostic_original.json et diagnostic_adapte.json

| Groupe | Initial correct/total | Adapté correct/total | F1 macro initial | F1 macro adapté |
| --- | --- | --- | --- | --- |
| Scénarios de diagnostic | 25/30 | 30/30 | 0,8283 | 1,0000 |
| Premiers scénarios | 2/4 | 3/4 | 0,5000 | 0,7778 |
| Variantes de longueur | 4/6 | 6/6 | 0,5556 | 1,0000 |
| Politique d’entrée (abstention) | 5/5 | 5/5 | — | — |

Champs classification_groups et pipeline. La dernière ligne mesure les vérifications d'entrée et non les classes.

## Valeurs manquantes

Versions exactes des licences CC BY de rédaction non attestées dans les fichiers du dépôt : à compléter. Licence risque non vérifiée. Environnements historiques Colab, BERTScore ACI-Bench, réévaluation du corpus original après adaptation et taux d'erreur de Whisper : à compléter. Aucune valeur inventée.
