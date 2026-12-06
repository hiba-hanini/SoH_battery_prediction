# Données d'Impact & Green AI — Guide Rapide pour la Démo

Ce dossier contient uniquement les données **propres et prêtes à l'emploi** (sans logs bruts CodeCarbon ni fichiers temporaires) pour construire une démo (Streamlit, React, notebook ou slides).

## Fichiers disponibles

| Fichier | Format | Contenu utile pour la démo |
|---|---|---|
| `impact_summary.csv` | CSV | Tableau plat des **8 modèles** triés par MAE : `mae_macro_cell_pts`, `mean_signed_bias_pts`, `overestimation_gt5_pct`, `underestimation_lt5_pct`, `training_wall_seconds`, `training_energy_wh`, `training_emissions_mg_co2e`, `inference_wall_seconds`, `inference_latency_ms_per_origin`, `inference_energy_wh`, `artifact_bytes`. |
| `impact_comparison.json` | JSON | Même données + `mae_by_domain_pts` par corpus (`domain_b346...`, `domain_d18b...`, `domain_e304...`), `protocol` et `comparisons` pré-calculées (`lightgbm_vs_gru_simple`, `gru_modifie_vs_lightgbm`, `lightgbm_soh_vs_gru_modifie`, etc.). |
| `green_levers.json` | JSON | Résultats des 3 leviers mesurés : `green_coding_numpy_vs_pandas` (`27.8×` extraction, `-47.4%` énergie), `usage_reduction_policies` (`stride_8_ref`, `stride_16` `-46.0%`, `stride_32` `-72.5%`, `cascade_ols_to_lgbm`), `data_efficiency_curve` (`25%`, `50%`, `75%`, `100%`). |
| `figures/fig1..5_*.png` | PNG (300 DPI) | 5 graphiques prêts à afficher directement dans l'interface de démo ou la présentation. |
| `ANALYSE_IMPACT_PRESENTATION.md` | Markdown | Synthèse complète, matrice ACV multi-critères, arbre des conséquences, et plan en 4 slides. |

## Exemple rapide d'utilisation en Python (Streamlit / Plotly)

```python
import json
import pandas as pd

summary = pd.read_csv("reports/impact/impact_summary.csv")
comparison = json.loads(open("reports/impact/impact_comparison.json", encoding="utf-8").read())
levers = json.loads(open("reports/impact/green_levers.json", encoding="utf-8").read())
```

## Pour régénérer les données si besoin

```bash
pip install -r requirements-impact.txt
python analyze_impact.py
python analyze_green_levers.py
python plot_impact.py
```
