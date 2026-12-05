# LightGBM seul

Soumission LightGBM autonome, sans dépendance au modèle physique ou à `for_students`.
Le modèle utilise les 27 colonnes d'entrée, des statistiques causales de
l'historique et quatre caractéristiques d'horizon. La prédiction est ancrée
sur le dernier SoH CU disponible et contrainte à être décroissante selon
l'EFC cible.

## Entraînement

Depuis la racine du dépôt :

```bash
python train_lightgbm_pure.py
```

Le modèle final est entraîné sur tout `train.parquet` et écrit dans
`submissions/lightgbm_pure/model.txt`. Pour reproduire la validation sur les
105 cellules train et les 26 cellules test :

```bash
python train_lightgbm_pure.py \
  --data val_split/train.parquet \
  --output submissions/lightgbm_pure/model.txt
python evaluate_future_soh.py \
  --data-dir val_split \
  --report submissions/lightgbm_pure/validation_report.json \
  -- python evaluate_future_soh.py \
  --worker submissions/lightgbm_pure/submission.py
```

Après cette évaluation, relancez `python train_lightgbm_pure.py` pour restaurer
le modèle final entraîné sur l'ensemble des cellules.

Sur ce split, avec 600 itérations et la graine 2026, le MAE macro mesuré est
**2.6595 points** sur 341 289 paires. Le modèle hybride réentraîné sur ce même
split obtient **2.7581**, et le GRU modifié **2.8321**. Le rapport détaillé est
dans `validation_report.json`. Le modèle final fourni dans ce dossier est
entraîné sur les 131 cellules ; son score sur ces mêmes cellules ne serait
pas une mesure indépendante.

## Interface

`submission.py` expose `load_model()` et `predict(model, history_df,
target_efc)`. Le fichier `requirements.txt` contient uniquement les dépendances
nécessaires à l'inférence.
