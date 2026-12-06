"""Génère les 4 figures haute définition (300 DPI) pour la présentation d'impact."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_JSON = ROOT / "reports" / "impact" / "impact_comparison.json"
DEFAULT_FIG_DIR = ROOT / "reports" / "impact" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
})

FAMILY_COLORS = {
    "Gradient Boosting": "#059669",      # vert émeraude
    "Deep Learning (GRU)": "#6d28d9",    # violet profond
    "Baseline fournie": "#d97706",       # ambre
    "Statistique simple": "#0284c7",     # bleu clair
    "Baseline zéro-paramètre": "#64748b",
}


def format_bytes(n):
    if n == 0:
        return "0 o"
    if n < 1024:
        return f"{n} o"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} Ko"
    return f"{n / (1024 * 1024):.2f} Mo"


def format_energy(wh):
    if wh <= 0:
        return "0 Wh"
    if wh < 0.01:
        return f"{wh * 1000:.2f} mWh"
    if wh < 1.0:
        return f"{wh * 1000:.1f} mWh"
    return f"{wh:.2f} Wh"


def plot_fig1_pareto(report, fig_dir):
    models = report["models"]
    fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=300)

    ax.axvspan(0.055, 0.72, ymin=0.02, ymax=0.20, color="#dcfce7", alpha=0.60, zorder=1)
    ax.text(
        0.0022, 1.8, "Zone Optimum Green AI\n(MAE < 3,5 pts & Énergie < 0,5 Wh)",
        color="#15803d", fontsize=9.2, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdf4", ec="#16a34a", lw=1.1), zorder=5
    )
    ax.annotate(
        "", xy=(0.055, 2.3), xytext=(0.012, 1.9),
        arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.3, ls="--"), zorder=4
    )

    # Positions explicites (x_wh, y_pts) garantissant 0 chevauchement
    text_positions = {
        "mean_rate": (3.2e-4, 21.8),
        "persistence": (2.2e-4, 13.0),
        "ols_physique": (1.8e-4, 8.2),
        "gru_simple": (3.2e-3, 8.6),
        "ridge_linear": (3.5e-2, 11.4),
        "lightgbm": (1.6e-1, 6.8),
        "lightgbm_soh_features": (2.0, 1.6),
        "gru_modifie": (3.6, 5.4),
    }

    plotted_families = set()
    for name, item in models.items():
        e_wh = item["training_energy_wh"]
        x_val = max(e_wh, 5e-5)
        y_val = item["mae_macro_cell_pts"]
        fam = item["family"]
        color = FAMILY_COLORS[fam]
        size = max(70, min(650, 70 + np.log1p(item["artifact_bytes"]) * 38))
        lbl = fam if fam not in plotted_families else None
        plotted_families.add(fam)

        ax.scatter(
            x_val, y_val, s=size, color=color, edgecolors="#0f172a", linewidths=1.1,
            alpha=0.9, zorder=4, label=lbl
        )

        tx, ty = text_positions[name]
        e_txt = "0 Wh (aucun entr.)" if e_wh == 0 else format_energy(e_wh)
        tag = f"{item['label']}\nMAE {y_val:.2f} pts | {e_txt}"
        ax.annotate(
            tag, xy=(x_val, y_val), xytext=(tx, ty), textcoords="data",
            fontsize=8.5, fontweight="bold" if "lightgbm" in name or "gru_modifie" in name else "normal",
            color="#0f172a", va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=color, lw=1.0, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    # Flèche front de Pareto entre lightgbm_soh_features et gru_modifie
    e_lgbs = models["lightgbm_soh_features"]["training_energy_wh"]
    y_lgbs = models["lightgbm_soh_features"]["mae_macro_cell_pts"]
    e_grum = models["gru_modifie"]["training_energy_wh"]
    y_grum = models["gru_modifie"]["mae_macro_cell_pts"]
    ratio_e = e_grum / e_lgbs
    ax.annotate(
        "", xy=(e_lgbs, y_lgbs), xytext=(e_grum, y_grum),
        arrowprops=dict(arrowstyle="<->", color="#dc2626", lw=1.6, ls="--"), zorder=5
    )
    ax.annotate(
        f"À features égales :\nLightGBM {ratio_e:.1f}× plus sobre",
        xy=(np.sqrt(e_lgbs * e_grum), (y_lgbs + y_grum) / 2),
        xytext=(1.9, 9.6), textcoords="data",
        color="#b91c1c", fontsize=8.6, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#ef4444", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
        zorder=6,
    )

    ax.set_xscale("log")
    ax.set_xlim(2e-5, 55.0)
    ax.set_ylim(0.0, 24.8)
    ax.set_xlabel("Énergie d'entraînement consommée (Wh, échelle logarithmique — estimation CodeCarbon CPU+RAM)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Erreur MAE macro par cellule (points de % SoH, plus bas = meilleur)", fontsize=10.5, fontweight="bold")
    ax.set_title("Front de Pareto Frugalité vs Précision — Prédiction du SoH des Batteries Aéronautiques", fontsize=13.5, fontweight="bold", pad=14, color="#0f172a")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2, title="Famille de modèles", title_fontsize=9.5)

    fig.text(
        0.01, 0.01,
        f"Protocole : validation stricte par cellule disjointe (train=105 cellules / test=26 cellules, {report['protocol']['test_rows']} pts, stride=8). Taille des cercles proportionnelle à log(taille modèle).",
        fontsize=8.2, color="#475569"
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out = fig_dir / "fig1_pareto_frugalite_precision.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_fig2_duel_lightgbm_vs_gru(report, fig_dir):
    models = report["models"]
    order = ["gru_simple", "lightgbm", "lightgbm_soh_features", "gru_modifie"]
    labels = [
        "GRU simple\n(baseline)",
        "LightGBM\n(dépôt)",
        "LightGBM\n(soh_features)",
        "GRU modifié\n(AnchoredGRU)",
    ]
    colors = ["#d97706", "#10b981", "#047857", "#6d28d9"]

    maes = [models[k]["mae_macro_cell_pts"] for k in order]
    energies = [models[k]["training_energy_wh"] for k in order]
    times = [models[k]["training_wall_seconds"] for k in order]
    latencies = [models[k]["inference_latency_ms_per_origin"] for k in order]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.8), dpi=300)

    # Panneau A : MAE
    ax = axes[0]
    bars = ax.bar(labels, maes, color=colors, edgecolor="#0f172a", width=0.58, zorder=3)
    for bar, val in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f} pts", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    c_gm_lgb = report["comparisons"]["gru_modifie_vs_lightgbm"]
    c_lgb_gs = report["comparisons"]["lightgbm_vs_gru_simple"]
    ax.annotate(
        f"-{c_lgb_gs['error_reduction_pct']:.1f} %",
        xy=(1, maes[1] + 0.45), xytext=(0, maes[0] + 0.55),
        ha="center", fontsize=8.8, fontweight="bold", color="#047857",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.3),
    )
    e_ratio_gm_lgb = energies[3] / energies[1]
    ax.annotate(
        f"-{c_gm_lgb['error_reduction_pct']:.1f} % vs dépôt\n(mais {e_ratio_gm_lgb:.1f}× plus d'énergie !)",
        xy=(3, maes[3] + 0.45), xytext=(2.05, 4.75),
        ha="center", fontsize=8.3, fontweight="bold", color="#5b21b6",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#7c3aed", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#6d28d9", lw=1.2),
    )
    ax.set_ylim(0, 5.7)
    ax.set_ylabel("MAE macro (pts de % SoH)", fontweight="bold")
    ax.set_title("A. Erreur de prédiction (plus bas = mieux)", fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelsize=8.8)

    # Panneau B : Energie d'entraînement (log)
    ax = axes[1]
    bars = ax.bar(labels, energies, color=colors, edgecolor="#0f172a", width=0.58, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 45.0)
    for bar, val in zip(bars, energies):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.25, format_energy(val), ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ratio_repo = energies[3] / energies[1]
    ratio_soh = energies[3] / energies[2]
    ax.text(
        1.5, 22.0,
        f"LightGBM dépôt : {ratio_repo:.1f}× moins d'énergie\nLightGBM soh_features : {ratio_soh:.1f}× moins",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec="#059669", lw=1.0),
    )
    ax.set_ylabel("Énergie d'entraînement (Wh, éch. log)", fontweight="bold")
    ax.set_title("B. Coût énergétique d'entraînement", fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelsize=8.8)

    # Panneau C : Temps d'entraînement + latence inférence
    ax = axes[2]
    bars = ax.bar(labels, times, color=colors, edgecolor="#0f172a", width=0.58, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(2.0, 4500.0)
    for bar, t_val, lat in zip(bars, times, latencies):
        t_lbl = f"{t_val:.1f} s" if t_val < 120 else f"{t_val / 60:.1f} min"
        ax.text(bar.get_x() + bar.get_width() / 2, t_val * 1.22, f"{t_lbl}\n({lat:.1f} ms/orig)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Temps d'entraînement (s, éch. log)", fontweight="bold")
    ax.set_title("C. Temps d'entraînement & latence inférence", fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelsize=8.8)

    fig.suptitle("Duel LightGBM vs GRU : Performance, Énergie et Temps de Calcul (CodeCarbon, France)", fontsize=14, fontweight="bold", y=0.98, color="#0f172a")
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    out = fig_dir / "fig2_duel_lightgbm_vs_gru.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_fig3_alternatives_et_risques(report, fig_dir):
    models = report["models"]
    ordered = sorted(models.keys(), key=lambda k: models[k]["mae_macro_cell_pts"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Gauche : MAE complète des 8 modèles + coût
    y_pos = np.arange(len(ordered))
    maes = [models[k]["mae_macro_cell_pts"] for k in ordered]
    colors = [FAMILY_COLORS[models[k]["family"]] for k in ordered]
    labels = [models[k]["label"] for k in ordered]

    bars = ax1.barh(y_pos, maes, color=colors, edgecolor="#0f172a", height=0.62, zorder=3)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax1.set_xlim(0, 29.5)
    ax1.set_xlabel("MAE macro par cellule (pts de % SoH)", fontweight="bold")
    ax1.set_title("A. De la baseline naïve au ML frugal : toutes les alternatives", fontweight="bold", pad=10)

    for bar, k in zip(bars, ordered):
        item = models[k]
        val = item["mae_macro_cell_pts"]
        t = item["training_wall_seconds"]
        t_str = "0 s" if t == 0 else (f"{t * 1000:.0f} ms" if t < 1 else (f"{t:.1f} s" if t < 120 else f"{t / 60:.1f} min"))
        sz_str = format_bytes(item["artifact_bytes"])
        ax1.text(val + 0.35, bar.get_y() + bar.get_height() / 2, f"{val:.2f} pts  ({t_str} | {sz_str})", va="center", ha="left", fontsize=8.4, color="#0f172a")

    # Droite : Risques opérationnels (> +5 pts surestimation vs < -5 pts sous-estimation)
    over5 = [models[k]["overestimation_gt5_pct"] for k in ordered]
    under5 = [models[k]["underestimation_lt5_pct"] for k in ordered]
    h = 0.34
    ax2.barh(y_pos - h / 2, over5, height=h, color="#dc2626", edgecolor="#7f1d1d", label="Surestimation > +5 pts (Risque sécurité vol)", zorder=3)
    ax2.barh(y_pos + h / 2, under5, height=h, color="#f59e0b", edgecolor="#78350f", label="Sous-estimation < -5 pts (Dépose prématurée / déchets)", zorder=3)
    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(ordered))
    ax2.set_xlim(0, max(max(over5), max(under5)) * 1.24)
    ax2.set_xlabel("% des prédictions s'écartant de plus de 5 points de SoH", fontweight="bold")
    ax2.set_title("B. Impact opérationnel des erreurs sévères (±5 pts)", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    for i, (ov, un) in enumerate(zip(over5, under5)):
        ax2.text(ov + 0.6, y_pos[i] - h / 2, f"{ov:.1f}%", va="center", fontsize=8.0, color="#991b1b", fontweight="bold")
        ax2.text(un + 0.6, y_pos[i] + h / 2, f"{un:.1f}%", va="center", fontsize=8.0, color="#92400e", fontweight="bold")

    fig.suptitle("Alternatives Légères & Traduction des Erreurs en Risques Industriels (Holdout 26 cellules)", fontsize=14, fontweight="bold", y=0.98, color="#0f172a")
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    out = fig_dir / "fig3_alternatives_legeres_et_risques.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#0f172a", fontsize_t=10.0, fontsize_b=8.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=3
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.032, title, ha="center", va="top", fontsize=fontsize_t, fontweight="bold", color=title_color, zorder=4)
    ax.text(x + w / 2, y + h / 2 - 0.022, body, ha="center", va="center", fontsize=fontsize_b, color="#1e293b", linespacing=1.32, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4",
        color=color, linewidth=1.6, connectionstyle="arc3,rad=0.0", zorder=2
    )
    ax.add_patch(arr)


def plot_fig4_arbre_consequences(report, fig_dir):
    lgb_repo = report["models"]["lightgbm"]
    lgb_soh = report["models"]["lightgbm_soh_features"]

    fig, ax = plt.subplots(figsize=(16.0, 9.0), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Titre principal
    ax.text(0.5, 0.965, "Arbre des Conséquences — Prédiction Frugale du SoH des Batteries Aéronautiques", ha="center", va="top", fontsize=15.5, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.925, "Comment une meilleure prévision du vieillissement réduit les déchets, renforce la sécurité en vol et diminue les coûts", ha="center", va="top", fontsize=10.5, color="#475569")

    # En-têtes de colonnes
    for cx, lbl in [(0.135, "1. LEVIER IA FRUGAL"), (0.435, "2. EFFETS OPÉRATIONNELS DIRECTS"), (0.79, "3. IMPACTS ENVIRONNEMENTAUX, SOCIAUX & ÉCO")]:
        ax.text(cx, 0.875, lbl, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#334155")

    # Colonne 1 : Levier IA
    draw_box(
        ax, 0.03, 0.36, 0.21, 0.44,
        "Prédiction SoH Précise\n& Frugale (LightGBM)",
        f"• MAE : {lgb_soh['mae_macro_cell_pts']:.2f} à {lgb_repo['mae_macro_cell_pts']:.2f} pts SoH\n"
        f"  (vs 21,8 pts baseline naïve)\n"
        f"• Entraînement : {lgb_repo['training_wall_seconds']:.0f} s | {lgb_repo['training_energy_wh']:.2f} Wh\n"
        f"  ({lgb_repo['training_emissions_mg_co2e']:.1f} mgCO2e en France)\n"
        f"• Inférence CPU : {lgb_repo['inference_latency_ms_per_origin']:.1f} ms / origine\n"
        f"  (0 GPU, compatible avionique)\n"
        f"• Risque >+5 pts réduit à {lgb_soh['overestimation_gt5_pct']:.1f} %",
        fc="#ecfdf5", ec="#059669", title_color="#065f46", fontsize_t=10.8, fontsize_b=8.8
    )

    # Colonne 2 : 3 effets directs
    draw_box(
        ax, 0.31, 0.67, 0.25, 0.16,
        "Remplacement au Juste Moment",
        "Fin des déposes préventives trop précoces\net ciblage exact du seuil critique (~80 % SoH)",
        fc="#eff6ff", ec="#2563eb", title_color="#1e40af"
    )
    draw_box(
        ax, 0.31, 0.46, 0.25, 0.16,
        "Détection du Coude d'Usure",
        "Anticipation de l'accélération non linéaire\n(lithium plating / impédance) avant vol",
        fc="#eff6ff", ec="#2563eb", title_color="#1e40af"
    )
    draw_box(
        ax, 0.31, 0.25, 0.25, 0.16,
        "Espacement Rationnel des Check-ups",
        "Moins d'essais complets immobilisants (CU)\net moins de campagnes destructives au banc",
        fc="#eff6ff", ec="#2563eb", title_color="#1e40af"
    )

    # Colonne 3 : 3 impacts finaux
    draw_box(
        ax, 0.63, 0.67, 0.34, 0.16,
        "IMPACT ENVIRONNEMENTAL (ACV Multi-Critères)",
        "• CO₂ / Énergie : 250–1 000 kWh/pack économisés (>10⁶× coût IA)\n"
        "• Métaux & Eau : -déchets NMC (Li, Ni, Co), -eau salars, 2nde vie 80%\n"
        "• Matériel & Flux : 0 GPU neuf (DEEE évité), télémétrie résumée / EFC",
        fc="#f0fdf4", ec="#16a34a", title_color="#166534", fontsize_b=8.1
    )
    draw_box(
        ax, 0.63, 0.46, 0.34, 0.16,
        "IMPACT SOCIAL & SÉCURITÉ EN VOL",
        "• Sécurité accrue des phases critiques (décollage, montée, remise de gaz)\n"
        "• Confiance opérateur : alertes explicables (SHAP) pour ingénieurs MRO\n"
        "• Accélère la décarbonation régionale (Daher EcoPulse, TBM, Kodiak)",
        fc="#eef2ff", ec="#4f46e5", title_color="#3730a3", fontsize_b=8.3
    )
    draw_box(
        ax, 0.63, 0.25, 0.34, 0.16,
        "IMPACT ÉCONOMIQUE & INDUSTRIEL",
        "• Baisse des immobilisations imprévues (AOG) et retards d'exploitation\n"
        "• Réduction directe des coûts de maintenance et du stock de packs\n"
        "• Transfert rapide sur nouveaux aéronefs sans années d'essais labo",
        fc="#fffbeb", ec="#d97706", title_color="#92400e", fontsize_b=8.3
    )

    # Flèches Col 1 -> Col 2 (bords réels incluant pad=0.012)
    draw_arrow(ax, 0.252, 0.64, 0.298, 0.75, "#059669")
    draw_arrow(ax, 0.252, 0.56, 0.298, 0.54, "#059669")
    draw_arrow(ax, 0.252, 0.48, 0.298, 0.33, "#059669")

    # Flèches Col 2 -> Col 3
    draw_arrow(ax, 0.572, 0.75, 0.618, 0.75, "#16a34a")
    draw_arrow(ax, 0.572, 0.71, 0.618, 0.36, "#d97706")
    draw_arrow(ax, 0.572, 0.54, 0.618, 0.54, "#4f46e5")
    draw_arrow(ax, 0.572, 0.33, 0.618, 0.71, "#16a34a")
    draw_arrow(ax, 0.572, 0.31, 0.618, 0.31, "#d97706")

    # Bandeau inférieur : Garde-fous / Effet rebond (3e ordre)
    draw_box(
        ax, 0.03, 0.035, 0.94, 0.165,
        "Lucidité, Réduction des Usages & Garde-fous (Effets de 3e ordre & Effets Rebonds)",
        "1. Calcul & R&D : ré-entraînement événementiel sur dérive (pas quotidien) et suivi du coût caché d'expérimentation (~10–30× un run final).\n"
        "2. Sécurité : maintien de check-ups espacés + bornage conservateur (l'IA complète les contrôles physiques sans jamais les supprimer).\n"
        "3. Effet rebond aviation (Jevons) : la baisse des coûts MRO doit remplacer des vols thermiques, pas augmenter le volume de vols d'affaires.\n"
        "4. Réduction des usages : inférence espacée (-46 % à -72,5 % d'énergie) ou secours OLS physique 4 params (32 o, MAE 5,79 pts) sur BMS.",
        fc="#fef2f2", ec="#dc2626", title_color="#991b1b", fontsize_t=10.0, fontsize_b=8.2
    )

    out = fig_dir / "fig4_arbre_des_consequences.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_green_levers(green_data, fig_dir):
    gc = green_data["green_coding_numpy_vs_pandas"]
    usages = green_data["usage_reduction_policies"]
    curve = green_data["data_efficiency_curve"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.6), dpi=300)

    # Panneau A : Green Coding (Pandas .iloc vs NumPy vectorisé)
    ax = axes[0]
    labels_a = ["Pandas .iloc\n(dépôt)", "NumPy vectorisé\n(Green Coding)"]
    times_a = [gc["pandas_pipeline"]["wall_seconds"], gc["numpy_pipeline"]["wall_seconds"]]
    energies_a = [gc["pandas_pipeline"]["energy_wh"] * 1000.0, gc["numpy_pipeline"]["energy_wh"] * 1000.0]
    x_a = np.arange(len(labels_a))
    w = 0.34

    ax_e = ax.twinx()
    b1 = ax.bar(x_a - w / 2, times_a, width=w, color="#0284c7", edgecolor="#0f172a", label="Temps entr. (s)", zorder=3)
    b2 = ax_e.bar(x_a + w / 2, energies_a, width=w, color="#10b981", edgecolor="#0f172a", label="Énergie entr. (mWh)", zorder=3)

    for bar, val in zip(b1, times_a):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f} s", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0369a1")
    for bar, val in zip(b2, energies_a):
        ax_e.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f} mWh", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#047857")

    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, max(times_a) * 1.38)
    ax_e.set_ylim(0, max(energies_a) * 1.38)
    ax_e.grid(False)
    ax.set_ylabel("Temps d'entraînement (s)", fontweight="bold", color="#0369a1")
    ax_e.set_ylabel("Énergie d'entraînement (mWh)", fontweight="bold", color="#047857")
    ax.set_title("A. Green Coding : vectorisation NumPy", fontweight="bold", pad=10)
    ax.text(
        0.5, 0.87,
        f"MAE identique ({gc['numpy_pipeline']['mae_macro_cell_pts']:.2f} pts)\n"
        f"{gc['full_train_speedup']:.1f}× plus rapide | -{gc['full_train_energy_savings_pct']:.0f} % énergie\n"
        f"(extraction paires : {gc['make_pairs_speedup']:.0f}× plus rapide)",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#059669", lw=1.0), zorder=5
    )

    # Panneau B : Réduction des usages à l'inférence
    ax = axes[1]
    order_b = ["stride_8_ref", "stride_16", "stride_32", "cascade_ols_to_lgbm"]
    labels_b = ["Stride 8\n(réf. 3 185)", "Stride 16\n(1 597 orig.)", "Stride 32\n(806 orig.)", "Cascade naïve\n(OLS→LGBM)"]
    colors_b = ["#059669", "#0ea5e9", "#0284c7", "#dc2626"]
    en_b = [usages[k]["inference_energy_wh"] * 1000.0 for k in order_b]
    maes_b = [usages[k]["mae_macro_cell_pts"] for k in order_b]
    sav_b = [usages[k]["energy_savings_vs_stride8_pct"] for k in order_b]

    bars_b = ax.bar(labels_b, en_b, color=colors_b, edgecolor="#0f172a", width=0.56, zorder=3)
    ax.set_ylim(0, max(en_b) * 1.32)
    for bar, en, mae, sav, k in zip(bars_b, en_b, maes_b, sav_b, order_b):
        if k == "stride_8_ref":
            delta_txt = "référence"
        elif sav >= 0:
            delta_txt = f"-{sav:.0f} % énergie"
        else:
            delta_txt = f"+{-sav:.0f} % (99% LGBM)"
        ax.text(
            bar.get_x() + bar.get_width() / 2, en + 0.8,
            f"{en:.1f} mWh\nMAE {mae:.2f} pts\n({delta_txt})",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a"
        )
    ax.set_ylabel("Énergie d'inférence (mWh)", fontweight="bold")
    ax.set_title("B. Réduction des usages à l'inférence", fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelsize=8.4)

    # Panneau C : Sobriété en données d'entraînement
    ax = axes[2]
    fracs = [int(round(c["fraction"] * 100)) for c in curve]
    maes_c = [c["mae_macro_cell_pts"] for c in curve]
    en_c = [c["training_energy_wh"] * 1000.0 for c in curve]
    cells_c = [c["n_train_cells"] for c in curve]

    ax_c2 = ax.twinx()
    l1 = ax.plot(fracs, maes_c, marker="o", markersize=8, lw=2.3, color="#6d28d9", label="MAE macro (pts)", zorder=4)
    l2 = ax_c2.plot(fracs, en_c, marker="s", markersize=7, lw=2.0, ls="--", color="#059669", label="Énergie entr. (mWh)", zorder=3)

    m_offsets = [10, 10, 10, -22]
    e_offsets = [-15, -15, -16, 9]
    for x_v, y_m, y_e, nc, mo, eo in zip(fracs, maes_c, en_c, cells_c, m_offsets, e_offsets):
        ax.annotate(f"{y_m:.2f} pts\n({nc} cell.)", xy=(x_v, y_m), xytext=(0, mo), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#5b21b6")
        ax_c2.annotate(f"{y_e:.1f} mWh", xy=(x_v, y_e), xytext=(0, eo), textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold", color="#047857")

    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f} %" for f in fracs], fontweight="bold")
    ax.set_ylim(2.7, 4.45)
    ax_c2.set_ylim(0, 62.0)
    ax_c2.grid(False)
    ax.set_ylabel("MAE macro holdout (pts SoH)", fontweight="bold", color="#5b21b6")
    ax_c2.set_ylabel("Énergie d'entraînement (mWh)", fontweight="bold", color="#047857")
    ax.set_xlabel("Part des cellules d'entraînement utilisées", fontweight="bold")
    ax.set_title("C. Sobriété en données d'entraînement", fontweight="bold", pad=10)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.2, frameon=True, facecolor="white")

    fig.suptitle("Leviers Mesurés de Sobriété : Green Coding, Réduction des Usages & Données (LightGBM)", fontsize=13.8, fontweight="bold", y=0.98, color="#0f172a")
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    out = fig_dir / "fig5_green_coding_et_usages.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Génère les graphiques d'impact pour la soutenance.")
    parser.add_argument("--input", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--green-input", type=Path, default=ROOT / "reports" / "impact" / "green_levers.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    report = json.loads(args.input.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_pareto(report, args.output_dir)
    plot_fig2_duel_lightgbm_vs_gru(report, args.output_dir)
    plot_fig3_alternatives_et_risques(report, args.output_dir)
    plot_fig4_arbre_consequences(report, args.output_dir)
    count = 4
    if args.green_input.exists():
        green_data = json.loads(args.green_input.read_text(encoding="utf-8"))
        plot_fig5_green_levers(green_data, args.output_dir)
        count = 5
    print(f"{count} figures générées dans {args.output_dir}")


if __name__ == "__main__":
    main()
