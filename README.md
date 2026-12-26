# Néphro · Apprentissage supervisé

Outil pédagogique, sans usage clinique. Utiliser uniquement des données anonymisées.

## Présentation de soutenance

[Consulter la présentation Néphro (PDF, 10 diapositives)](Nephro_Presentation.pdf).

## Vidéo de démonstration

[Voir ou télécharger la démonstration de Néphro (MP4, 1 min 37 s)](Nephro_Demonstration.mp4) : parcours des six pages, entraînement, évaluation et prédictions.

## Lancement

Sous Windows (Python 3.11 ou 3.12), double-cliquer sur Lancer.cmd. Une première installation peut nécessiter Internet. Pour un environnement neuf, ouvrir un terminal dans ce dossier et exécuter :

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Sur Linux/macOS :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Ouvrir l'adresse affichée par Streamlit (http://localhost:8501 par défaut). Python 3.12 et les versions de `requirements.txt` ont été utilisés pour les tests reproductibles ci-dessous.

## Organisation du dépôt

```text
app.py                 Point d’entrée et navigation
pages/                 Six pages Streamlit (données → prédiction)
src/core.py            Nettoyage, prétraitement, modèles, métriques
src/ui.py              Fonctions de présentation, cache et état de session
models/exemple.joblib  Forêt aléatoire et prétraitement déjà ajustés
data/ckd.csv           Données publiques UCI
data/patients.csv      Deux exemples sans cible (issus du jeu UCI)
verify.py              Vérifications numériques et export exemple
generate_evidence.py   Mesures reproductibles et rapport JSON
test_pages.py          Test automatisé des six pages
requirements.txt       Versions de dépendances
```

## Parcours

1. Données. Utiliser le CSV intégré ou importer un CSV de même structure. La cible classification contient ckd (positif) et notckd. L'identifiant est exclu. Changer de cible binaire constitue un exercice distinct.
2. Visualisation. Choisir des mesures et des catégories. Les graphiques utilisent les valeurs observées avant imputation.
3. Nettoyage. Vérifier les absences, espaces, tabulations et extrêmes. Les colonnes sg, al et su sont des modalités codées. Les extrêmes statistiques ne sont pas supprimés. L'export transformé sert à l'inspection, ne pas le réimporter pour entraîner les modèles.
4. Modélisation. Comparer les cinq modèles utilise les réglages affichés pour le modèle sélectionné et les valeurs initiales pour les autres. Optimiser par grille s'applique au modèle sélectionné. La pondération est aussi évaluée pour les arbres et forêts. Le découpage suppose une ligne par patient. Les imports avec mesures répétées ne sont pas pris en charge. Chaque pli réajuste son propre prétraitement.
5. Évaluation. Examiner les scores, choisir un seuil et enregistrer. La moyenne CV du meilleur réglage peut être optimiste. Ne pas utiliser le test pour optimiser les réglages. Les importances par permutation portent sur les colonnes d'origine, celles par impureté sur les colonnes encodées.
6. Prédiction. Tester le formulaire ou data/patients.csv. L'exemple préentraîné utilise une forêt de 100 arbres au seuil 0,50. Les deux lignes sont extraites du jeu initial pour illustrer le format, sans valeur de validation indépendante. Pour restaurer un modèle de cette application, placer le fichier .joblib de confiance dans models et actualiser la page. Ne jamais ouvrir un fichier joblib d'origine inconnue.

Les fichiers de modèles sont locaux et partagés entre sessions. L'application est prévue pour un utilisateur local. Le modèle final sauvegardé lors d’une session est `models/final.joblib`, exclu de Git.

## Vérification reproductible

```bash
python verify.py
python test_pages.py
python generate_evidence.py
```

Cette dernière commande régénère le modèle de démonstration, compare les cinq modèles aux réglages initiaux de l’interface et les deux variantes pondérées, réalise une grille d’arbre et génère `reports/metrics.json` (non versionné). Les résultats dépendent du jeu de données et des versions : ne pas substituer les scores d’un réglage à ceux d’un autre. La forêt enregistrée sert à la démonstration, sans être nécessairement le meilleur modèle selon chaque métrique.

## Provenance

Rubini, L., Soundarapandian, P., & Eswaran, P. (2015). Chronic Kidney Disease [Dataset]. UCI Machine Learning Repository, https://doi.org/10.24432/C5G020 — CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
Copie CSV avec identifiant et cellules vides provenant de https://github.com/utkarsh-chaurasia/Chronic-Kideny-Disease-using-UCI-Dataset/blob/main/kidney_disease.csv
400 lignes, 24 attributs, une cible et un identifiant. Copie conservée du jeu CSV ; les espaces/tabulations, valeurs manquantes et formats numériques sont harmonisés par l'application, l'identifiant est exclu, la cible est convertie en 0/1, puis imputation et encodage sont appris dans le pipeline. Les valeurs manquantes sont imputées à partir des seules données d'apprentissage. Les résultats sur ce petit échantillon ne démontrent aucune performance clinique.
