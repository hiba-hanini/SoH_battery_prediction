"""Application de démonstration — Prévision de l'état de santé (SoH) des batteries · Daher × IA Pau.

Lancer depuis la racine du dépôt :
    python app/build_artifacts.py        # une seule fois (~2 min)
    streamlit run app/streamlit_app.py
"""
import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Daher · Prévision du SoH batteries", page_icon="🔋", layout="wide",
                   initial_sidebar_state="expanded")

import core  # noqa: E402
from core import COL, CORPUS_COL, CORPUS_NAME, EOL, INK, LABELS, LIGHT, LINE, MUTED, NAVY, RED, fmt  # noqa: E402

LOGO = core.APP / "assets" / "daher_logo.svg"
LOGO_WHITE = core.APP / "assets" / "daher_logo_white.svg"


def b64(path):
    return base64.b64encode(path.read_bytes()).decode()


# ------------------------------------------------------------------------------------------
# Charte graphique
# ------------------------------------------------------------------------------------------
st.markdown(f"""
<style>
  .block-container {{padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1280px;}}
  h1 {{color:{NAVY}; font-weight:800 !important; letter-spacing:-.4px; margin-bottom:.2rem;}}
  h2, h3, h4 {{color:{NAVY}; font-weight:700 !important;}}
  .kicker {{color:{RED}; font-weight:700; letter-spacing:2px; font-size:.78rem; text-transform:uppercase;
            margin-bottom:.1rem;}}
  .lead {{font-size:1.06rem; color:{MUTED}; max-width: 920px; margin-bottom:1.3rem;}}
  .topbar {{display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid {LINE};
            padding-bottom:.8rem; margin-bottom:1.4rem;}}
  .topbar img {{height:34px;}}
  .topbar .ctx {{color:{MUTED}; font-size:.86rem; text-align:right; line-height:1.35;}}
  .topbar .ctx b {{color:{NAVY};}}
  [data-testid="stMetric"] {{background:{LIGHT}; border-radius:10px; padding:14px 18px; border-left:4px solid {NAVY};}}
  [data-testid="stMetricValue"] {{color:{NAVY}; font-weight:750; font-size:1.6rem;}}
  [data-testid="stMetricLabel"] p {{color:{MUTED}; font-weight:600; font-size:.86rem;}}
  [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{white-space:normal !important;
      overflow:visible !important; text-overflow:clip !important;}}
  [data-testid="stMetricValue"] div {{white-space:normal !important; overflow:visible !important;}}
  .card {{border:1px solid {LINE}; border-radius:12px; padding:18px 20px; height:100%; background:white;}}
  .card h4 {{margin:0 0 .4rem 0; font-size:1.05rem;}}
  .card p {{color:{INK}; margin:0; font-size:.95rem; line-height:1.5;}}
  .card .num {{color:{RED}; font-weight:800; font-size:.8rem; letter-spacing:1.5px;}}
  .badge {{display:inline-block; padding:4px 12px; border-radius:999px; font-weight:700; font-size:.85rem;}}
  .b-ok {{background:#E3F4F0; color:#0C6B5C;}} .b-warn {{background:#FDF1DA; color:#8A5A00;}}
  .b-bad {{background:#FDE4E9; color:#A50E2B;}}
  .note {{color:{MUTED}; font-size:.85rem;}}
  [data-testid="stSidebar"] {{background:{NAVY};}}
  [data-testid="stSidebar"] * {{color:#E8EDF6;}}
  [data-testid="stSidebar"] header[data-testid="stNavSectionHeader"] {{color:#93A6C8 !important;
      text-transform:uppercase; letter-spacing:1.2px; font-size:.72rem;}}
  [data-testid="stSidebarNavLink"][aria-current="page"] {{background:rgba(255,255,255,.12);
      border-left:3px solid {RED};}}
  [data-testid="stSidebarNavLink"]:hover {{background:rgba(255,255,255,.07);}}
  .stTabs [data-baseweb="tab-list"] {{gap: 6px;}}
  .stTabs [aria-selected="true"] p {{color:{NAVY}; font-weight:700;}}
  [data-testid="stExpander"] summary p {{font-weight:600; color:{NAVY};}}
</style>
""", unsafe_allow_html=True)
st.logo(str(LOGO_WHITE), size="large")


def topbar():
    st.markdown(f"""<div class="topbar"><img src="data:image/svg+xml;base64,{b64(LOGO)}" alt="Daher"/>
      <div class="ctx"><b>Prévision de l'état de santé des batteries Li-ion</b><br/>
      Data Challenge IA Pau × Daher 2026 · modèle LightGBM « soh_features »</div></div>""",
                unsafe_allow_html=True)


def header(kicker, title, lead):
    topbar()
    st.markdown(f'<div class="kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="lead">{lead}</p>', unsafe_allow_html=True)


def card(num, title, text):
    st.markdown(f'<div class="card"><div class="num">{num}</div><h4>{title}</h4><p>{text}</p></div>',
                unsafe_allow_html=True)


def style(fig, height=440, ytitle=None, xtitle=None, title=None, legend=True):
    fig.update_layout(template="plotly_white", height=height, font=dict(size=13, color=INK),
                      margin=dict(l=10, r=20, t=80 if title else 36, b=10), hovermode="x unified",
                      showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      hoverlabel=dict(bgcolor="white", bordercolor=NAVY))
    if title:
        fig.update_layout(title=dict(text=title, x=0, y=.98, yanchor="top", font=dict(size=16, color=NAVY)))
    fig.update_xaxes(gridcolor=LINE, linecolor="#C9D1DE", title=xtitle)
    fig.update_yaxes(gridcolor=LINE, linecolor="#C9D1DE", title=ytitle)
    return fig


def plot(fig):
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False,
                                                           "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def low(s):
    return s[0].lower() + s[1:]


# ------------------------------------------------------------------------------------------
# Bloc réutilisable : prévision + statut + explication d'un historique
# ------------------------------------------------------------------------------------------
def status(f, pred, grid):
    """Recommandation de maintenance à partir de la trajectoire prévue."""
    if f["soh_cu"] < EOL:
        return "b-bad", "Fin de vie atteinte", "Le dernier check-up est déjà sous 80 % : planifier le remplacement.", np.nan
    below = np.where(pred < EOL)[0]
    if below.size:
        cross = grid[below[0]]
        remain = cross - f["efc0"]
        if remain <= 200:
            return "b-bad", "Remplacement à planifier", f"Seuil de 80 % prévu dans ≈ {fmt(remain, 0)} EFC.", cross
        return "b-warn", "À surveiller", f"Seuil de 80 % prévu dans ≈ {fmt(remain, 0)} EFC.", cross
    return "b-ok", "Aucune action", "Seuil de 80 % non atteint sur l'horizon analysé.", np.nan


def forecast_block(hist, horizon, kind, truth=None, key="fc"):
    efc0 = float(hist["EFC"].iloc[-1])
    grid = np.arange(efc0 + 10, efc0 + horizon + 1e-9, 10.0)
    pred, f = core.forecast(hist, grid, kind)
    lo, hi = core.interval(pred, grid - efc0)
    css, label, msg, cross = status(f, pred, grid)

    c = st.columns([1, 1, 1, 1.25])
    c[0].metric("Dernier check-up", fmt(f["soh_cu"], 1, "%"),
                help=f"Dernière vraie mesure de capacité, à {fmt(f['efc_cu'], 0)} EFC. Point d'ancrage de la prévision.")
    c[1].metric(f"Prévu à +{fmt(horizon, 0)} EFC", fmt(pred[-1], 1, "%"),
                delta=f"{fmt(pred[-1] - f['soh_cu'], 1)} pts", delta_color="off",
                help=f"Intervalle à 80 % : {fmt(lo[-1], 1)} – {fmt(min(hi[-1], 100), 1)} %.")
    eol_txt = "déjà atteint" if f["soh_cu"] < EOL else (fmt(cross, 0, "EFC") if np.isfinite(cross) else "au-delà")
    c[2].metric("Seuil 80 % prévu", eol_txt,
                help="Premier cycle où la prévision passe sous 80 % de SoH (fin de vie usuelle).")
    with c[3]:
        st.markdown(f"<div style='padding:6px 0 4px'><span class='note'>Recommandation</span><br/>"
                    f"<span class='badge {css}'>{label}</span><br/><span class='note'>{msg}</span></div>",
                    unsafe_allow_html=True)

    cu = core.checkups(hist)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[np.minimum(hi, 100), lo[::-1]], fill="toself",
                             fillcolor=COL["band"], line=dict(width=0), name="Intervalle à 80 %",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist["EFC"], y=hist["soh_last_cu"], name="Dernier check-up connu",
                             line=dict(color=COL["cu"], width=2, shape="hv")))
    fig.add_trace(go.Scatter(x=cu["EFC"], y=cu["SoH"], mode="markers", name="Check-ups (mesures)",
                             marker=dict(color=COL["cu"], size=7, symbol="diamond")))
    if truth is not None and len(truth):
        fig.add_trace(go.Scatter(x=truth["EFC"], y=truth["soh_pct"], name="SoH réel observé ensuite",
                                 line=dict(color=COL["truth"], width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=grid, y=pred, name="Prévision", line=dict(color=COL["pred"], width=3.5)))
    fig.add_hline(y=EOL, line_dash="dot", line_color=COL["eol"], annotation_text="Fin de vie 80 %",
                  annotation_position="bottom left", annotation_font_color=COL["eol"])
    fig.add_vline(x=efc0, line_color="#7A869E", line_width=1, annotation_text="Analyse",
                  annotation_position="top right")
    style(fig, 470, "SoH (%)", "Cycles équivalents (EFC)")
    plot(fig)

    out = pd.DataFrame({"efc_cible": grid, "horizon_efc": grid - efc0, "soh_prevu_pct": pred,
                        "borne_basse_80": lo, "borne_haute_80": np.minimum(hi, 100)})
    st.download_button("Exporter la prévision (CSV)", out.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       file_name="prevision_soh.csv", mime="text/csv", key=f"dl_{key}", icon=":material/download:")

    st.markdown("#### Pourquoi cette prévision ?")
    t_h = st.select_slider("Horizon expliqué", options=[int(x) for x in grid - efc0],
                           value=int(grid[-1] - efc0), format_func=lambda v: f"+{v} EFC", key=f"h_{key}")
    waterfall(hist, efc0 + t_h, kind)


def waterfall(hist, target, kind):
    f, base, t = core.explain(hist, target, kind)
    raw = f["soh_cu"] + base + t["contribution"].sum()
    fam = t.groupby("famille")["contribution"].sum().sort_values(key=np.abs, ascending=False)
    labels = ["Dernier check-up", "Chute moyenne apprise"] + list(fam.index) + ["SoH prévu"]
    vals = [f["soh_cu"], base] + list(fam.values) + [raw]
    left, right = st.columns([1.55, 1])
    with left:
        fig = go.Figure(go.Waterfall(
            orientation="h", y=labels, x=vals, measure=["absolute", "relative"] + ["relative"] * len(fam) + ["total"],
            text=[fmt(vals[0], 1, "%")] + [f"{v:+.2f} pt".replace(".", ",") for v in vals[1:-1]] + [fmt(raw, 1, "%")],
            textposition="outside", cliponaxis=False, connector=dict(line=dict(color="#C9D1DE")),
            decreasing=dict(marker=dict(color=COL["down"])), increasing=dict(marker=dict(color=COL["up"])),
            totals=dict(marker=dict(color=NAVY))))
        cums = np.cumsum(vals[:-1])
        lo, hi = min(cums.min(), raw), max(cums.max(), f["soh_cu"])
        pad = max(1.0, (hi - lo) * .3)
        style(fig, 430, legend=False)
        fig.update_layout(hovermode="closest", margin=dict(l=10, r=70, t=10, b=10))
        fig.update_xaxes(range=[lo - pad, hi + pad], title="SoH (%)")
        fig.update_yaxes(autorange="reversed")
        plot(fig)
    with right:
        neg, pos = fam[fam < 0], fam[fam > 0]
        txt = f"Le modèle part du dernier check-up (**{fmt(f['soh_cu'], 1, '%')}**) et lui retire la chute moyenne " \
              f"apprise (**{fmt(base, 2)} pt**). Ensuite :\n"
        for name, v in neg.head(2).items():
            txt += f"\n- **{name}** abaisse la prévision de {fmt(-v, 2)} pt ;"
        for name, v in pos.head(2).items():
            txt += f"\n- **{name}** la relève de {fmt(v, 2)} pt ;"
        txt += f"\n\nRésultat : **{fmt(min(raw, f['soh_cu'] + 1), 1, '%')}**."
        st.markdown(txt)
        st.caption("Rouge : fait baisser le SoH prévu · vert : le fait remonter. Contributions SHAP exactes "
                   "calculées par LightGBM (elles s'additionnent pour donner la prévision).")
    with st.expander("Détail des 12 variables les plus influentes pour cette prévision"):
        top = t.reindex(t["contribution"].abs().sort_values(ascending=False).index).head(12)
        st.dataframe(top[["libellé", "famille", "valeur", "contribution"]].rename(columns={
            "libellé": "Variable", "famille": "Famille", "valeur": "Valeur mesurée",
            "contribution": "Effet sur le SoH prévu (pt)"}).style.format(
            {"Valeur mesurée": "{:.3g}", "Effet sur le SoH prévu (pt)": "{:+.2f}"}),
            hide_index=True, use_container_width=True)


# ------------------------------------------------------------------------------------------
# Pages
# ------------------------------------------------------------------------------------------
def page_home():
    header("Vue d'ensemble", "Anticiper le vieillissement des batteries",
           "Un outil d'aide à la décision qui prévoit l'état de santé (SoH) futur d'une cellule Li-ion à partir de "
           "son historique d'utilisation, explique chaque prévision et fonctionne sur un simple processeur.")
    summary, comp, _ = core.impact()
    m = summary.set_index("model")
    lgb_ = m.loc["lightgbm_soh_features"]
    c = st.columns(5)
    c[0].metric("Erreur moyenne", fmt(lgb_["mae_macro_cell_pts"], 2, "pts"),
                help="MAE moyenne par cellule sur 26 cellules jamais vues à l'entraînement (val_split/test).")
    c[1].metric("Gain vs GRU Daher", f"−{(1 - lgb_['mae_macro_cell_pts'] / m.loc['gru_simple', 'mae_macro_cell_pts']) * 100:.0f} %",
                help="Réduction d'erreur par rapport au GRU fourni (gru_simple).")
    c[2].metric("Énergie", fmt(lgb_["training_energy_wh"], 2, "Wh"),
                help="Énergie d'entraînement mesurée avec CodeCarbon, CPU Intel i5 sans GPU.")
    c[3].metric("Par prévision", fmt(lgb_["inference_latency_ms_per_origin"], 1, "ms"), help="Temps de calcul d'une analyse complète, sur CPU.")
    c[4].metric("Taille", fmt(lgb_["artifact_bytes"] / 1e6, 1, "Mo"))

    st.markdown("### Trois engagements")
    a, b, d = st.columns(3)
    with a:
        card("01 · PRÉCIS", "Le meilleur compromis mesuré",
             "Sur 8 approches comparées, LightGBM « soh_features » obtient l'erreur la plus faible "
             f"({fmt(lgb_['mae_macro_cell_pts'], 2)} pts), à égalité avec un réseau récurrent quatre fois plus énergivore.")
    with b:
        card("02 · EXPLICABLE", "Chaque prévision se justifie",
             "Le modèle part de la dernière vraie mesure (check-up) et détaille, variable par variable, ce qui "
             "accélère ou freine l'usure : température, état de charge, courant, vitesse d'usure passée.")
    with d:
        card("03 · SOBRE ET DÉPLOYABLE", "Prêt pour l'atelier",
             "Moins de 1 Wh pour l'entraîner, quelques millisecondes par prévision, aucun GPU, dépendances "
             "figées : il s'intègre à un outil de maintenance existant.")

    st.markdown("### Comment ça marche")
    s = st.columns(4)
    steps = [("1", "Historique", "Résumés d'utilisation de la cellule : cycles, température, courant, état de charge."),
             ("2", "Ancrage", "On repart du dernier check-up, seule vraie mesure de capacité."),
             ("3", "Prévision", "LightGBM prévoit la chute de SoH pour chaque horizon demandé."),
             ("4", "Décision", "Statut de maintenance, intervalle de confiance et explication.")]
    for col, (n, t, x) in zip(s, steps):
        with col:
            card(f"ÉTAPE {n}", t, x)

    st.markdown("### Explorer")
    p = st.columns(3)
    p[0].page_link(PAGES["diag"], label="Diagnostiquer une cellule", icon=":material/monitor_heart:", use_container_width=True)
    p[1].page_link(PAGES["xai"], label="Comprendre le modèle", icon=":material/psychology:", use_container_width=True)
    p[2].page_link(PAGES["impact"], label="Impact environnemental", icon=":material/eco:", use_container_width=True)
    p = st.columns(3)
    p[0].page_link(PAGES["upload"], label="Analyser vos propres données", icon=":material/upload_file:", use_container_width=True)
    p[1].page_link(PAGES["perf"], label="Performance et fiabilité", icon=":material/verified:", use_container_width=True)
    p[2].page_link(PAGES["prod"], label="Mise en production", icon=":material/rocket_launch:", use_container_width=True)

    with st.expander("Lexique"):
        st.markdown("""
- **SoH (State of Health)** : capacité actuelle ÷ capacité d'origine × 100. Fin de vie usuelle : **80 %**.
- **EFC (Equivalent Full Cycles)** : cycles complets équivalents = (Ah chargés + Ah déchargés) ÷ (2 × capacité).
- **Check-up** : test de capacité ponctuel, seule mesure directe du SoH.
- **MAE** : erreur absolue moyenne, en points de SoH.
- **Corpus** : famille de cellules (D0 3,0 Ah · D1 5,0 Ah · D2 2,5 Ah en usage chaud).
""")


def default_origin(g, opts):
    """Date d'analyse par défaut : la dernière où la cellule est encore au-dessus de 88 % (cas parlant)."""
    ok = [o for o in opts if g["soh_last_cu"].iloc[o] >= 88]
    return ok[-1] if ok else opts[len(opts) // 3]


def page_diag():
    header("Outil · Diagnostic", "Diagnostiquer une cellule",
           "Choisissez une cellule et la date d'analyse : le modèle ne voit que le passé. Les 26 cellules proposées "
           "n'ont jamais été vues pendant l'entraînement, la réalité observée ensuite permet de juger la prévision.")
    cat, df = core.catalog(), core.test_cells()
    with st.container(border=True):
        c = st.columns([1.5, 1.3, 2, 1.4])
        corpus = c[0].selectbox("Corpus", list(CORPUS_NAME), format_func=CORPUS_NAME.get, key="d_corpus")
        cells = cat[cat["corpus"] == corpus]
        short = dict(zip(cells["cell_id"], "Cellule " + cells["num"].astype(str).str.zfill(2) + " · " + cells["cell_id"].str[5:11]))
        cell = c[1].selectbox("Cellule", cells["cell_id"], format_func=short.get,
                              key="d_cell")
        g = df[df["cell_id"] == cell].reset_index(drop=True)
        opts = list(range(8, len(g) - 8, 8))
        origin = c[2].select_slider("Date d'analyse", options=opts, help="Le modèle ne voit que l'historique jusqu'à ce point.",
                                    value=default_origin(g, opts),
                                    format_func=lambda o: f"{g['EFC'].iloc[o]:,.0f} EFC".replace(",", " "),
                                    key=f"d_origin_{cell}")
        horizon = c[3].select_slider("Horizon de prévision", options=[100, 200, 300, 400, 500, 750, 1000],
                                     value=400, format_func=lambda v: f"{v} EFC", key="d_h")
        show_truth = st.toggle("Afficher le SoH réel observé ensuite (validation)", value=True)
    hist = g.iloc[: origin + 1].drop(columns=["soh_pct"])
    efc0 = g["EFC"].iloc[origin]
    truth = g[(g.index >= origin) & (g["EFC"] <= efc0 + horizon)] if show_truth else None
    forecast_block(hist, horizon, "holdout", truth, key="diag")


def page_upload():
    header("Outil · Vos données", "Analyser vos propres données",
           "Déposez l'historique d'une ou plusieurs cellules (CSV ou Parquet, au format du challenge). "
           "La prévision utilise le modèle de production, entraîné sur les 131 cellules.")
    df_t = core.test_cells()
    ex = df_t[df_t["cell_id"] == df_t["cell_id"].iloc[0]].drop(columns=["soh_pct", "corpus"]).iloc[:400]
    c = st.columns([2, 1])
    up = c[0].file_uploader("Historique de cellule", type=["csv", "parquet"],
                            help="Une ligne par bloc d'utilisation, colonnes du schéma officiel (schema.json).")
    c[1].markdown("<br/>", unsafe_allow_html=True)
    c[1].download_button("Télécharger un fichier exemple", ex.to_csv(index=False).encode("utf-8"),
                         file_name="exemple_historique_cellule.csv", mime="text/csv", icon=":material/download:",
                         use_container_width=True)
    with c[1].expander("Colonnes attendues"):
        st.write(", ".join(f"`{x}`" for x in core.RAW))
    if up is None:
        st.info("Aucun fichier déposé. Utilisez le fichier exemple pour tester le parcours.", icon=":material/info:")
        return
    try:
        data = pd.read_parquet(up) if up.name.endswith(".parquet") else pd.read_csv(up, sep=None, engine="python")
    except Exception as e:  # message clair plutôt qu'une trace Python
        st.error(f"Lecture impossible : {e}")
        return
    miss = core.missing_columns(data)
    if miss:
        st.error("Colonnes manquantes : " + ", ".join(miss))
        return
    if "cell_id" in data.columns and data["cell_id"].nunique() > 1:
        cell = st.selectbox("Cellule à analyser", sorted(data["cell_id"].unique()))
        data = data[data["cell_id"] == cell]
    if "point_index" in data.columns:
        data = data.sort_values("point_index")
    data = data.reset_index(drop=True)
    st.success(f"{len(data)} lignes lues · historique jusqu'à {fmt(data['EFC'].iloc[-1], 0)} EFC.", icon=":material/check_circle:")
    horizon = st.select_slider("Horizon de prévision", options=[100, 200, 300, 400, 500, 750, 1000], value=400,
                               format_func=lambda v: f"{v} EFC")
    forecast_block(data, horizon, "prod", key="up")


def page_xai():
    header("Explicabilité", "Comprendre le modèle",
           "Ce que le modèle a appris sur le vieillissement des cellules, calculé sur 8 000 prévisions faites pour "
           "des cellules jamais vues. Chaque point est une contribution SHAP exacte : de combien une variable a "
           "déplacé le SoH prévu.")
    X, C, meta = core.holdout_shap()
    fam_imp = C.abs().T.groupby(lambda v: core.FAMILY_OF[v]).sum().T.mean().sort_values()
    var_imp = C.abs().mean().sort_values(ascending=False)

    st.markdown("### Ce qui pèse le plus dans une prévision")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(x=fam_imp.values, y=fam_imp.index, orientation="h", marker_color=NAVY,
                               text=[fmt(v, 2) for v in fam_imp.values], textposition="outside", cliponaxis=False))
        style(fig, 380, xtitle="Effet moyen sur le SoH prévu (pts)", title="Par famille de variables", legend=False)
        fig.update_layout(hovermode="closest", margin=dict(r=50))
        plot(fig)
    with b:
        top = var_imp.head(10)[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=[LABELS[v] for v in top.index], orientation="h",
                               marker_color=[core.CORPUS_COL["D0"]] * len(top),
                               text=[fmt(v, 2) for v in top.values], textposition="outside", cliponaxis=False))
        style(fig, 380, xtitle="Effet moyen sur le SoH prévu (pts)", title="Les 10 variables les plus influentes",
              legend=False)
        fig.update_layout(hovermode="closest", margin=dict(r=50))
        plot(fig)

    st.markdown("### Ce que le modèle a appris")
    st.caption("Lecture automatique : sens de l'effet quand la variable augmente (corrélation de rang entre la "
               "valeur et sa contribution). À confronter à l'expertise électrochimique de Daher.")
    cands = [v for v in var_imp.index if not v.startswith(("h", "log_h", "days_ahead", "n_rows"))][:6]
    cols = st.columns(3)
    for i, v in enumerate(cands):
        proj = v.startswith("proj_")  # chutes projetées : valeurs négatives, on raisonne sur leur ampleur
        x = -X[v] if proj else X[v]
        rho = x.rank().corr(C[v].rank())
        if not np.isfinite(rho):
            continue
        sens = "abaisse" if rho < 0 else "relève"
        force = "nettement" if abs(rho) > .6 else "modérément" if abs(rho) > .3 else "légèrement"
        quand = "Plus cette chute projetée est importante" if proj else "Quand cette valeur augmente"
        with cols[i % 3]:
            card(core.FAMILY_OF[v].upper(), LABELS[v],
                 f"{quand}, le modèle <b>{sens} {force}</b> le SoH prévu "
                 f"(effet moyen {fmt(var_imp[v], 2)} pt).")
        if i % 3 == 2:
            cols = st.columns(3)

    st.markdown("### Explorer l'effet d'une variable")
    c = st.columns([1, 2])
    with c[0]:
        var = st.selectbox("Variable", list(var_imp.index[:20]), format_func=LABELS.get)
        st.markdown(f"**Famille :** {core.FAMILY_OF[var]}  \n**Effet moyen :** {fmt(var_imp[var], 2)} pt")
        st.caption("Chaque point est une prévision. Au-dessus de zéro, la variable relève le SoH prévu ; en dessous, "
                   "elle l'abaisse. La ligne suit l'effet moyen.")
    with c[1]:
        fig = go.Figure()
        for corpus, idx in meta.groupby("corpus").groups.items():
            fig.add_trace(go.Scattergl(x=X.loc[idx, var], y=C.loc[idx, var], mode="markers", name=corpus,
                                       marker=dict(size=5, opacity=.45, color=CORPUS_COL[corpus])))
        q = pd.qcut(X[var].rank(method="first"), 20, labels=False)
        trend = pd.DataFrame({"x": X[var], "y": C[var]}).groupby(q).median()
        fig.add_trace(go.Scatter(x=trend["x"], y=trend["y"], name="Effet moyen", line=dict(color=INK, width=3)))
        fig.add_hline(y=0, line_color="#9AA5B8")
        style(fig, 400, "Effet sur le SoH prévu (pts)", LABELS[var])
        fig.update_layout(hovermode="closest")
        plot(fig)

    with st.expander("Vue experte : distribution des effets (graphique « beeswarm » SHAP)"):
        top = list(var_imp.index[:12])
        fig = go.Figure()
        rng = np.random.default_rng(0)
        for i, v in enumerate(top):
            x = X[v].to_numpy(float)
            r = (pd.Series(x).rank(pct=True)).to_numpy()
            fig.add_trace(go.Scattergl(x=C[v], y=i + rng.uniform(-.3, .3, len(x)), mode="markers", showlegend=False,
                                       marker=dict(size=3, color=r, colorscale=[[0, "#2C6BC9"], [1, RED]],
                                                   showscale=(i == 0),
                                                   colorbar=dict(title="Valeur", tickvals=[0, 1],
                                                                 ticktext=["basse", "haute"]))))
        fig.update_yaxes(tickvals=list(range(len(top))), ticktext=[LABELS[v] for v in top], autorange="reversed")
        style(fig, 560, xtitle="Effet sur le SoH prévu (pts)", legend=False)
        fig.update_layout(hovermode="closest")
        plot(fig)

    with st.expander("Les 54 variables du modèle, par famille"):
        rows = [(fam, LABELS[v], v) for fam, vs in core.FAMILIES.items() for v in vs]
        st.dataframe(pd.DataFrame(rows, columns=["Famille", "Variable", "Nom technique"]), hide_index=True,
                     use_container_width=True, height=360)


def page_perf():
    header("Explicabilité · Fiabilité", "Performance et fiabilité",
           "Évaluation sur 26 cellules jamais vues (val_split/test), avec le protocole officiel : une analyse tous "
           "les 8 relevés, une prévision pour chaque horizon futur. Score = erreur moyenne par cellule.")
    p = core.holdout_predictions()
    summary, comp, _ = core.impact()
    per_cell = p["err"].abs().groupby(p["cell_id"]).mean()
    ref = summary.set_index("model").loc["lightgbm_soh_features"]
    c = st.columns(4)
    c[0].metric("Erreur moyenne (MAE)", fmt(per_cell.mean(), 2, "pts"))
    c[1].metric("Prévisions à ± 2 pts", f"{(p['err'].abs() <= 2).mean() * 100:.0f} %")
    c[2].metric("Surestimations > 5 pts", fmt(ref["overestimation_gt5_pct"], 1, "%"),
                help="Part des prévisions trop optimistes de plus de 5 points : risque opérationnel "
                     "(source : reports/impact).")
    c[3].metric("Biais moyen", f"+{fmt(ref['mean_signed_bias_pts'], 2)} pt",
                help="Positif = le modèle est en moyenne légèrement optimiste (source : reports/impact).")

    t1, t2, t3, t4 = st.tabs(["Comparaison des modèles", "Selon l'horizon", "Par corpus", "Prévu vs réel"])
    with t1:
        s = summary.sort_values("mae_macro_cell_pts", ascending=False)
        colors = [RED if m == "lightgbm_soh_features" else "#9AA5B8" for m in s["model"]]
        fig = go.Figure(go.Bar(x=s["mae_macro_cell_pts"], y=s["label"], orientation="h", marker_color=colors,
                               text=[fmt(v, 2, "pts") for v in s["mae_macro_cell_pts"]], textposition="outside",
                               cliponaxis=False))
        style(fig, 400, xtitle="Erreur moyenne par cellule (pts de SoH) — plus court = meilleur", legend=False)
        fig.update_layout(hovermode="closest", margin=dict(r=70))
        plot(fig)
        st.caption("Source : reports/impact/impact_summary.csv — mêmes 26 cellules de test pour les 8 modèles.")
    with t2:
        p2 = p.assign(b=pd.cut(p["h"], core.H_BINS, labels=core.H_NAMES, right=False))
        g = p2.groupby("b", observed=True)
        mae = p2.groupby(["b", "cell_id"], observed=True)["err"].apply(lambda e: e.abs().mean()).groupby("b", observed=True).mean()
        q10, q90 = g["err"].quantile(.1), g["err"].quantile(.9)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=mae.index.astype(str), y=mae.values, name="Erreur moyenne", marker_color=NAVY,
                             text=[fmt(v, 2) for v in mae.values], textposition="outside"))
        fig.add_trace(go.Scatter(x=q90.index.astype(str), y=q90.values, name="Surestimation (90e centile)",
                                 mode="lines+markers", line=dict(color=RED, dash="dot")))
        fig.add_trace(go.Scatter(x=q10.index.astype(str), y=q10.values, name="Sous-estimation (10e centile)",
                                 mode="lines+markers", line=dict(color=COL["up"], dash="dot")))
        style(fig, 420, "Points de SoH", "Horizon de prévision (EFC après la date d'analyse)")
        plot(fig)
        st.info("L'incertitude grandit avec l'horizon. Ces écarts servent à tracer l'intervalle à 80 % affiché "
                "dans le diagnostic.", icon=":material/info:")
    with t3:
        models = ["lightgbm_soh_features", "gru_modifie", "lightgbm", "gru_simple"]
        fig = go.Figure()
        palette = [RED, "#2C6BC9", "#7A869E", "#C9D1DE"]
        for m, col in zip(models, palette):
            d = comp["models"][m]["mae_by_domain_pts"]
            fig.add_trace(go.Bar(x=[CORPUS_NAME[core.CORPUS[k]] for k in d], y=list(d.values()),
                                 name=comp["models"][m]["label"], marker_color=col))
        style(fig, 420, "Erreur moyenne (pts)")
        fig.update_layout(barmode="group", hovermode="closest")
        plot(fig)
        st.warning("D1 (5,0 Ah) ne compte qu'une cellule de test et D2 deux : leurs scores sont indicatifs. "
                   "Un nouveau type de cellule demandera quelques check-ups avant une confiance pleine.",
                   icon=":material/warning:")
    with t4:
        fig = go.Figure(go.Histogram2d(x=p["truth"], y=p["pred"], nbinsx=60, nbinsy=60,
                                       colorscale=[[0, "white"], [.05, "#D6E2F5"], [1, NAVY]], showscale=False))
        fig.add_trace(go.Scatter(x=[30, 101], y=[30, 101], mode="lines", line=dict(color=RED, dash="dash"),
                                 name="Prévision parfaite"))
        style(fig, 480, "SoH prévu (%)", "SoH réel (%)")
        fig.update_layout(hovermode="closest")
        plot(fig)
        st.caption(f"{len(p):,} prévisions. Plus les cases foncées suivent la diagonale, meilleure est la prévision.".replace(",", " "))


def page_impact():
    header("Responsabilité · Environnement", "Impact environnemental",
           "Toutes les mesures proviennent du dépôt (reports/impact) : énergie mesurée avec CodeCarbon sur un CPU "
           "Intel i5 sans GPU, mix électrique français, sur les mêmes 26 cellules de test.")
    summary, comp, lev = core.impact()
    m = summary.set_index("model")
    L, G = m.loc["lightgbm_soh_features"], m.loc["gru_modifie"]
    c = st.columns(4)
    c[0].metric("Énergie", fmt(L["training_energy_wh"], 2, "Wh"),
                help="Énergie d'entraînement : environ une ampoule LED de 10 W allumée 2 minutes.")
    c[1].metric("CO₂e", fmt(L["training_emissions_mg_co2e"], 1, "mg"),
                help="Émissions de l'entraînement (mix électrique français).")
    c[2].metric("vs GRU modifié", f"÷ {L['training_energy_wh'] and G['training_energy_wh'] / L['training_energy_wh']:.1f}".replace(".", ","),
                help="Énergie d'entraînement du GRU modifié divisée par celle de LightGBM, pour une erreur quasi identique.")
    c[3].metric("Matériel", "CPU seul", help="Aucun GPU : pas de matériel neuf, fonctionne sur un poste existant.")

    t1, t2, t3, t4 = st.tabs(["Précision vs énergie", "Réduire les usages", "Green coding", "Cycle de vie et conséquences"])
    with t1:
        s = summary[summary["training_energy_wh"] > 0]
        short = {"lightgbm_soh_features": "LightGBM soh_features (retenu)", "gru_modifie": "GRU modifié",
                 "lightgbm": "LightGBM (dépôt)", "gru_simple": "GRU Daher", "ridge_linear": "Ridge",
                 "ols_physique": "OLS physique", "mean_rate": "Taux moyen"}
        pos = {"lightgbm_soh_features": "bottom center", "gru_modifie": "top center", "lightgbm": "top center",
               "gru_simple": "top center", "ridge_linear": "top center", "ols_physique": "top center",
               "mean_rate": "bottom center"}
        fig = go.Figure()
        for _, r in s.iterrows():
            chosen = r["model"] == "lightgbm_soh_features"
            fig.add_trace(go.Scatter(
                x=[r["training_energy_wh"]], y=[r["mae_macro_cell_pts"]], mode="markers+text",
                text=[short.get(r["model"], r["label"])], textposition=pos.get(r["model"], "top center"),
                textfont=dict(color=RED if chosen else INK, size=12), showlegend=False, cliponaxis=False,
                marker=dict(size=22 if chosen else 13, color=RED if chosen else "#7A869E",
                            line=dict(color="white", width=2), symbol="star" if chosen else "circle"),
                hovertemplate=f"<b>{r['label']}</b><br>Énergie : %{{x:.4f}} Wh<br>MAE : %{{y:.2f}} pts<br>"
                              f"Taille : {fmt(r['artifact_bytes'] / 1e3, 1)} Ko<extra></extra>"))
        style(fig, 470, "Erreur moyenne (pts) — plus bas = meilleur", "Énergie d'entraînement (Wh, échelle log)",
              legend=False)
        fig.update_xaxes(type="log", range=[np.log10(s["training_energy_wh"].min()) - .5,
                                             np.log10(s["training_energy_wh"].max()) + .6])
        fig.update_yaxes(range=[0, 24])
        fig.update_layout(hovermode="closest")
        plot(fig)
        st.markdown(f"**Lecture :** le GRU modifié et LightGBM « soh_features » ont une précision équivalente "
                    f"({fmt(G['mae_macro_cell_pts'], 2)} vs {fmt(L['mae_macro_cell_pts'], 2)} pts), mais LightGBM consomme "
                    f"**{fmt(G['training_energy_wh'] / L['training_energy_wh'], 1)}× moins d'énergie** et s'entraîne "
                    f"**{fmt(G['training_wall_seconds'] / L['training_wall_seconds'], 1)}× plus vite**. Les modèles plus "
                    "légers (Ridge, OLS physique) restent des solutions de secours embarquables, mais avec 2× plus d'erreur."
                    )
        with st.expander("Tableau complet des 8 modèles"):
            t = summary[["label", "family", "mae_macro_cell_pts", "overestimation_gt5_pct", "training_wall_seconds",
                         "training_energy_wh", "training_emissions_mg_co2e", "inference_latency_ms_per_origin",
                         "artifact_bytes"]].rename(columns={
                "label": "Modèle", "family": "Famille", "mae_macro_cell_pts": "MAE (pts)",
                "overestimation_gt5_pct": "Surestim. > 5 pts (%)", "training_wall_seconds": "Entraînement (s)",
                "training_energy_wh": "Énergie (Wh)", "training_emissions_mg_co2e": "CO₂e (mg)",
                "inference_latency_ms_per_origin": "Latence (ms)", "artifact_bytes": "Taille (octets)"})
            st.dataframe(t.style.format({"MAE (pts)": "{:.2f}", "Surestim. > 5 pts (%)": "{:.1f}",
                                         "Entraînement (s)": "{:.1f}", "Énergie (Wh)": "{:.4f}", "CO₂e (mg)": "{:.2f}",
                                         "Latence (ms)": "{:.2f}", "Taille (octets)": "{:,.0f}"}),
                         hide_index=True, use_container_width=True)
    with t2:
        u = lev["usage_reduction_policies"]
        keys = ["stride_8_ref", "stride_16", "stride_32"]
        names = ["Tous les 8 relevés (référence)", "Tous les 16 relevés", "Tous les 32 relevés"]
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Bar(x=names, y=[u[k]["inference_energy_wh"] * 1000 for k in keys], marker_color=NAVY,
                                   text=[f"−{u[k]['energy_savings_vs_stride8_pct']:.0f} %" if k != keys[0] else "réf."
                                         for k in keys], textposition="outside", cliponaxis=False))
            style(fig, 380, "Énergie d'inférence (mWh)", title="Espacer les analyses", legend=False)
            fig.update_layout(hovermode="closest")
            plot(fig)
        with b:
            fig = go.Figure(go.Bar(x=names, y=[u[k]["mae_macro_cell_pts"] for k in keys], marker_color="#7A869E",
                                   text=[fmt(u[k]["mae_macro_cell_pts"], 2) for k in keys], textposition="outside",
                                   cliponaxis=False))
            style(fig, 380, "Erreur moyenne (pts)", title="… pour une précision presque inchangée", legend=False)
            fig.update_layout(hovermode="closest")
            plot(fig)
        st.info("Recommandation d'usage : lancer une analyse tous les 16 relevés (ou après un vol sévère) économise "
                "46 % d'énergie pour +0,09 pt d'erreur. Mesuré sur le LightGBM du dépôt.", icon=":material/eco:")
        d = pd.DataFrame(lev["data_efficiency_curve"])
        fig = go.Figure(go.Scatter(x=d["n_train_cells"], y=d["mae_macro_cell_pts"], mode="lines+markers+text",
                                   text=[f"{fmt(e * 1000, 0)} mWh" for e in d["training_energy_wh"]],
                                   textposition="top center", line=dict(color=NAVY, width=3), marker=dict(size=9)))
        style(fig, 340, "Erreur moyenne (pts)", "Nombre de cellules d'entraînement",
              title="Sobriété en données : combien de cellules faut-il tester ?", legend=False)
        fig.update_layout(hovermode="closest")
        plot(fig)
    with t3:
        gc = lev["green_coding_numpy_vs_pandas"]
        c = st.columns(3)
        c[0].metric("Extraction des variables", f"{gc['make_pairs_speedup']:.1f}× plus rapide".replace(".", ","))
        c[1].metric("Entraînement complet", f"{gc['full_train_speedup']:.1f}× plus rapide".replace(".", ","))
        c[2].metric("Énergie économisée", f"−{gc['full_train_energy_savings_pct']:.0f} %",
                    help=f"Écart de MAE : {fmt(gc['mae_diff_pts'], 4)} pt (résultat identique).")
        st.markdown("""
- **Calcul vectorisé NumPy** au lieu de découpages Pandas répétés : même résultat, deux fois moins d'énergie.
- **Variables calculées une seule fois par date d'analyse**, réutilisées pour tous les horizons.
- **Un seul fichier de variables partagé** (`soh_features.py`) entre entraînement et production : pas de divergence.
- **Dépendances figées** (`lightgbm==4.7.0`, `numpy`, `pandas`) et exécution CPU portable, sans CUDA.
""")
    with t4:
        st.markdown("#### Analyse de cycle de vie multicritère")
        acv = pd.DataFrame([
            ["Énergie et climat", "Remplacer au vrai seuil de 80 % évite de fabriquer des packs trop tôt (énergie grise de la cellule).",
             "Entraînement < 1 Wh, inférence de quelques ms sur CPU ; données résumées par cycle."],
            ["Ressources et métaux critiques", "Moins de lithium, nickel, cobalt et graphite prélevés grâce aux déposes évitées.",
             "Aucun GPU dédié : pas de silicium ni de terres rares supplémentaires."],
            ["Eau", "L'extraction du lithium est très consommatrice d'eau : chaque pack préservé l'épargne.",
             "Pas de refroidissement de centre de calcul GPU."],
            ["Déchets", "Orientation fiable vers une seconde vie (stockage au sol) avant recyclage.",
             "Modèle de 2 Mo compatible avec le matériel existant : pas d'obsolescence."],
        ], columns=["Critère", "Cycle de vie de la batterie", "Cycle de vie de la solution numérique"])
        st.table(acv.set_index("Critère"))
        st.markdown("#### Arbre des conséquences")
        st.graphviz_chart(f"""
digraph {{
  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
  color="#C9D1DE"]; edge [color="#7A869E"];
  A [label="Prévision fiable\\net explicable du SoH", fillcolor="{NAVY}", fontcolor="white"];
  B1 [label="Remplacement au\\njuste moment", fillcolor="#E8EEF7"];
  B2 [label="Détection précoce\\ndu coude d'usure", fillcolor="#E8EEF7"];
  B3 [label="Check-ups espacés\\nrationnellement", fillcolor="#E8EEF7"];
  C1 [label="Environnement\\nmoins de packs, de métaux,\\nd'eau et de déchets", fillcolor="#E3F4F0"];
  C2 [label="Sécurité\\nmoins de batteries usées\\nen service", fillcolor="#E3F4F0"];
  C3 [label="Économie\\nmoins d'immobilisations\\net de stock", fillcolor="#E3F4F0"];
  G [label="Garde-fous\\n· prévision bornée au dernier CU\\n· check-ups maintenus\\n· ré-entraînement sur dérive\\n· éviter l'effet rebond", fillcolor="#FDE4E9"];
  A -> B1; A -> B2; A -> B3; B1 -> C1; B3 -> C1; B2 -> C2; B1 -> C3; B3 -> C3; C1 -> G [style=dashed]; C2 -> G [style=dashed];
}}""", use_container_width=True)


def page_prod():
    header("Responsabilité · Déploiement", "Mise en production",
           "Fiche d'identité du modèle et intégration dans un outil de maintenance existant.")
    summary, comp, _ = core.impact()
    L = summary.set_index("model").loc["lightgbm_soh_features"]
    b = core.model("prod")
    a, c2 = st.columns([1.1, 1])
    with a:
        st.markdown("#### Fiche du modèle")
        card_df = pd.DataFrame([
            ["Nom", "lightgbm_soh_features"],
            ["Type", "Gradient boosting (LightGBM), objectif L1"],
            ["Données d'entraînement", "131 cellules, 3 types (D0 3,0 Ah · D1 5,0 Ah · D2 2,5 Ah chaud)"],
            ["Entrées", "Historique de la cellule (27 colonnes résumées par bloc)"],
            ["Variables calculées", f"{b.num_feature()} variables physiques en 8 familles"],
            ["Sortie", "SoH prévu (%) pour chaque cycle cible demandé"],
            ["Taille / arbres", f"{fmt(core.PROD_MODEL.stat().st_size / 1e6, 1)} Mo · {b.num_trees()} arbres"],
            ["Latence", f"≈ {fmt(L['inference_latency_ms_per_origin'], 1)} ms par analyse (CPU, 1 cœur)"],
            ["Précision validée", f"{fmt(L['mae_macro_cell_pts'], 2)} pts de MAE sur 26 cellules jamais vues"],
            ["Dépendances", "lightgbm 4.7.0 · numpy · pandas (versions figées)"],
        ], columns=["Élément", "Valeur"])
        st.table(card_df.set_index("Élément"))
    with c2:
        st.markdown("#### Intégration")
        st.code('''from submissions.lightgbm_soh_features.submission import load_model, predict

model = load_model()                        # 2 Mo, chargé une fois
soh = predict(model, history_df, [500, 600, 800])
# history_df : historique de la cellule jusqu'à aujourd'hui
# -> SoH prévu (%) aux cycles 500, 600 et 800 EFC''', language="python")
        st.markdown("#### Garde-fous intégrés")
        st.markdown("""
- La prévision ne dépasse jamais le dernier check-up de plus de 1 point.
- Aucune donnée future ni interpolée n'est utilisée : seules les vraies mesures.
- Même code de variables en entraînement et en production.
""")
    st.markdown("#### Recommandations d'exploitation")
    r = st.columns(3)
    with r[0]:
        card("USAGE", "Aide à la décision", "Le modèle éclaire la planification de maintenance ; la décision "
             "de dépose reste humaine et s'appuie sur les check-ups.")
    with r[1]:
        card("SURVEILLANCE", "Suivre la dérive", "Comparer chaque nouveau check-up à la prévision ; ré-entraîner "
             "si l'erreur dépasse durablement l'intervalle à 80 %.")
    with r[2]:
        card("NOUVEAU TYPE", "Prudence initiale", "Sur un type de cellule inconnu, l'erreur peut doubler : attendre "
             "quelques check-ups et ajouter ces cellules à l'entraînement.")
    st.markdown("#### Limites connues")
    st.markdown("""
- Le **coude d'usure** brutal est difficile à anticiper avant qu'il ne commence : l'erreur y est la plus forte.
- Le modèle est en moyenne **légèrement optimiste** (biais d'environ +0,8 pt) : prévoir une marge de sécurité.
- Les corpus D1 et D2 comptent peu de cellules : leurs performances sont moins certaines.
""")


# ------------------------------------------------------------------------------------------
# Navigation
# ------------------------------------------------------------------------------------------
PAGES = {
    "home": st.Page(page_home, title="Vue d'ensemble", icon=":material/dashboard:", default=True),
    "diag": st.Page(page_diag, title="Diagnostic d'une cellule", icon=":material/monitor_heart:", url_path="diagnostic"),
    "upload": st.Page(page_upload, title="Analyser vos données", icon=":material/upload_file:", url_path="vos-donnees"),
    "xai": st.Page(page_xai, title="Comprendre le modèle", icon=":material/psychology:", url_path="explicabilite"),
    "perf": st.Page(page_perf, title="Performance et fiabilité", icon=":material/verified:", url_path="performance"),
    "impact": st.Page(page_impact, title="Impact environnemental", icon=":material/eco:", url_path="impact"),
    "prod": st.Page(page_prod, title="Mise en production", icon=":material/rocket_launch:", url_path="production"),
}
nav = st.navigation({
    "Synthèse": [PAGES["home"]],
    "Outil": [PAGES["diag"], PAGES["upload"]],
    "Explicabilité": [PAGES["xai"], PAGES["perf"]],
    "Responsabilité": [PAGES["impact"], PAGES["prod"]],
})
with st.sidebar:
    st.caption("Data Challenge IA Pau × Daher 2026")
nav.run()
