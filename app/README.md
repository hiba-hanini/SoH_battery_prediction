# Application Streamlit — Prévision du SoH (Daher × IA Pau 2026)

Interface de démonstration de la solution retenue : **LightGBM `lightgbm_soh_features`**.
Toutes les données, modèles et mesures viennent de ce dépôt.

## Lancer

```bash
pip install -r app/requirements.txt
python app/build_artifacts.py          # une seule fois (~3 min, CPU) — déjà fait si app/artifacts/ existe
streamlit run app/streamlit_app.py
```

## Pages

| Section | Page | Pour qui / pourquoi |
|---|---|---|
| Synthèse | Vue d'ensemble | décideurs : résultat, engagements, fonctionnement en 4 étapes |
| Outil | Diagnostic d'une cellule | ingénieurs maintenance : prévision, intervalle à 80 %, statut, explication, export CSV |
| Outil | Analyser vos données | clients / équipes : dépôt d'un historique CSV/Parquet, prévision avec le modèle de production |
| Explicabilité | Comprendre le modèle | experts batterie : importance SHAP, ce que le modèle a appris, effet d'une variable, beeswarm |
| Explicabilité | Performance et fiabilité | comparaison des 8 modèles, erreur selon l'horizon et le corpus, prévu vs réel |
| Responsabilité | Impact environnemental | mesures CodeCarbon, précision vs énergie, réduction des usages, green coding, ACV, conséquences |
| Responsabilité | Mise en production | fiche du modèle, intégration, garde-fous, limites |

## Sources

- `submissions/lightgbm_soh_features/` : modèle de production (131 cellules) et `soh_features.py`.
- `app/artifacts/model_holdout.txt` : même recette (`train_lightgbm_soh.train`) entraînée sur `val_split/train.parquet`
  (105 cellules) ; ses prévisions sur `val_split/test.parquet` (26 cellules jamais vues) donnent **2,840 pts** de MAE,
  identique à `reports/impact/impact_summary.csv`.
- `reports/impact/` : énergie, émissions, leviers green, comparaison des 8 modèles.
- `app/assets/daher_logo*.svg` : logo Daher (marque déposée), d'après fr.wikipedia.org/wiki/Fichier:Logo_de_Daher.svg.
