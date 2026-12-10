"""Dashboard de predicciones de taquilla por saga.

Ejecutar en local:  streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from taquilla import datos
from taquilla.datos import TEMPORADAS
from taquilla.modelos import METODOS
from taquilla.pipeline import ejecutar_saga

st.set_page_config(page_title="Predicción de taquilla por saga", page_icon="🎬", layout="wide")

# Colores fijos por método (siempre el mismo color para el mismo método)
COLORES = {
    "Retención media": "#257de0",
    "ARIMA": "#f47230",
    "Regresión de caída": "#00b894",
    "Comparables de temporada": "#f2a600",
    "Bass": "#ee7fac",
}
GRUPOS = {"saga": "#257de0", "comparable": "#9c9c9c"}

# Tema por defecto; cada saga puede cambiarlo con un bloque `tema:` en su config.yaml
TEMA_DEFECTO = {
    "primario": "#257de0",
    "fondo": "#FFFFFF",
    "fondo_lateral": "#F0F2F6",
    "texto": "#31333F",
    "fuente_titulos": "Source Sans 3",
    "fuente_texto": "Source Sans 3",
}


def aplicar_tema(t):
    """Inyecta el CSS del tema de la saga (colores y fuentes de Google Fonts)."""
    tit, txt = t["fuente_titulos"], t["fuente_texto"]
    url = ("https://fonts.googleapis.com/css2?family=" + tit.replace(" ", "+")
           + "&family=" + txt.replace(" ", "+") + ":wght@400;700&display=swap")
    st.markdown(f"""
<style>
@import url('{url}');
.stApp {{ background-color: {t['fondo']}; color: {t['texto']}; font-family: '{txt}', sans-serif; }}
.stApp p, .stApp li, .stApp label, .stApp td, .stApp th,
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {{ font-family: '{txt}', sans-serif; }}
.stApp h1, .stApp h2, .stApp h3 {{ font-family: '{tit}', sans-serif; color: {t['primario']}; }}
[data-testid="stHeader"] {{ background-color: {t['fondo']}; }}
[data-testid="stSidebar"] {{ background-color: {t['fondo_lateral']}; }}
[data-testid="stMetricValue"] {{ color: {t['primario']}; }}
[data-testid="stMultiSelectTagsContainer"] [data-tag] {{ background-color: {t['primario']}; }}
[data-testid="stRadioOption"][data-selected="true"] > div:nth-of-type(1) > div:first-child {{
    background-color: {t['primario']}; border-color: {t['primario']}; }}
</style>""", unsafe_allow_html=True)


def estilo(chart, t):
    """Aplica las fuentes y colores del tema a un gráfico de Altair."""
    return (chart.configure(background="transparent", font=f"'{t['fuente_texto']}', sans-serif")
                 .configure_title(font=f"'{t['fuente_titulos']}', sans-serif", color=t["primario"], fontSize=15)
                 .configure_axis(labelColor=t["texto"], titleColor=t["texto"])
                 .configure_legend(labelColor=t["texto"], titleColor=t["texto"]))


def m(x):
    return f"{x / 1e6:,.0f} M$".replace(",", ".")


@st.cache_data(show_spinner="Calculando previsiones…")
def calcular(saga, temporada, ratio):
    return ejecutar_saga(saga, temporada=temporada, ratio_semana1=ratio)


# ------------------------------------------------------------------ filtros
sagas = datos.listar_sagas()
nombres = {s: datos.cargar_config(s)["pelicula_nueva"] for s in sagas}

with st.sidebar:
    st.header("Filtros")
    saga = st.selectbox("Película", sagas, format_func=lambda s: nombres[s])
    cfg = datos.cargar_config(saga)
    tema = {**TEMA_DEFECTO, **(cfg.get("tema") or {})}
    temporadas = list(TEMPORADAS)
    temporada = st.selectbox(
        "Temporada de las comparables", temporadas,
        index=temporadas.index(cfg["temporada_comparables"]),
        format_func=lambda t: f"{t.capitalize()} · {TEMPORADAS[t]['descripcion']}",
        help="Por defecto, la de la fecha de estreno. Cambiarla te deja ver qué pasaría con otra estacionalidad.",
    )
    origen = st.radio("Paso de fin de semana a semana 1", ["comparables", "saga"],
                      index=0 if cfg["ratio_semana1"] == "comparables" else 1,
                      format_func={"comparables": "Mediana de las comparables", "saga": "Media de la saga"}.get)

aplicar_tema(tema)
GRUPOS["saga"] = tema["primario"]  # las curvas de la saga, con el color de la saga

r = calcular(saga, temporada, origen)
escenarios = list(r["previsiones"].escenario.unique())

with st.sidebar:
    escenario = st.selectbox("Escenario", escenarios, index=min(1, len(escenarios) - 1))
    metodos = st.multiselect("Métodos", list(METODOS), default=list(METODOS))
    st.caption("Datos: The Numbers (taquilla de EE. UU. y Canadá). Escenarios: " + cfg.get("fuentes_escenarios", ""))

if not metodos:
    st.warning("Elige al menos un método.")
    st.stop()

# ------------------------------------------------------------------ cabecera
st.title(f"🎬 {cfg['pelicula_nueva']}")
st.markdown(
    f"Estreno: **{pd.Timestamp(cfg['fecha_estreno']):%d/%m/%Y}** · Saga: {', '.join(r['saga'])}  \n"
    f"Comparables de **{temporada}**: {', '.join(r['comparables']) or 'ninguna en el catálogo'}"
)
if cfg.get("notas"):
    st.caption(cfg["notas"])

prev = r["previsiones"]
prev = prev[(prev.escenario == escenario) & prev.metodo.isin(metodos)]
tot = r["totales"]
tot = tot[(tot.escenario == escenario) & tot.metodo.isin(metodos)].set_index("metodo")

if escenario in cfg["escenarios"]:
    finde = cfg["escenarios"][escenario]
    st.markdown(f"Escenario **{escenario}**: {m(finde)} el primer fin de semana × {r['ratio']:.2f} "
                f"({r['origen_ratio']}) = **{m(finde * r['ratio'])}** la semana 1.")

# ------------------------------------------------------------------ KPIs
st.subheader(f"Recaudación prevista en {cfg['horizonte']} semanas")
cols = st.columns(len(metodos))
for c, met in zip(cols, metodos):
    if met not in tot.index:
        c.metric(met, "sin datos")
        continue
    etiqueta = f"★ {met}" if met == r["ganador"] else met
    banda = tot.loc[met]
    ayuda = f"Banda 80 %: {m(banda.ic_inf)} – {m(banda.ic_sup)}" if pd.notna(banda.ic_inf) else None
    c.metric(etiqueta, m(banda.total), help=ayuda)
st.caption("★ Método con menor error en la validación con las películas anteriores de la saga.")

# ------------------------------------------------------------------ gráficos de previsión
escala = alt.Scale(domain=list(COLORES), range=list(COLORES.values()))
EJE_M = "datum.value == 0 ? '0' : (datum.value >= 1e6 ? format(datum.value / 1e6, '.0f') : format(datum.value / 1e6, '.1f')) + ' M$'"
base = alt.Chart(prev).encode(
    x=alt.X("semana:Q", title="Semana en cartelera", axis=alt.Axis(tickMinStep=1)),
    color=alt.Color("metodo:N", scale=escala, legend=None),
)
tooltip = [alt.Tooltip("metodo:N", title="Método"), alt.Tooltip("semana:Q", title="Semana"),
           alt.Tooltip("prevision:Q", title="Previsión ($)", format=",.0f")]
hover = alt.selection_point(fields=["semana"], nearest=True, on="pointerover", empty=False)

semanal = (
    base.mark_line(strokeWidth=2).encode(
        y=alt.Y("prevision:Q", title="Recaudación semanal", scale=alt.Scale(type="log"),
                axis=alt.Axis(labelExpr=EJE_M, tickCount=5, gridOpacity=0.5)))
    + base.mark_area(opacity=0.08).encode(y="ic_inf:Q", y2="ic_sup:Q")
    + base.mark_circle(size=60).encode(y="prevision:Q", tooltip=tooltip,
                                       opacity=alt.condition(hover, alt.value(1), alt.value(0))).add_params(hover)
).properties(title="Recaudación semanal prevista (escala logarítmica)", height=360)

acum = prev.sort_values("semana").assign(acumulado=lambda d: d.groupby("metodo").prevision.cumsum())
acumulado = (
    alt.Chart(acum).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
        x=alt.X("semana:Q", title="Semana en cartelera", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("acumulado:Q", title="Recaudación acumulada", axis=alt.Axis(labelExpr=EJE_M)),
        color=alt.Color("metodo:N", scale=escala, legend=None),
        tooltip=[alt.Tooltip("metodo:N", title="Método"), alt.Tooltip("semana:Q", title="Semana"),
                 alt.Tooltip("acumulado:Q", title="Acumulado ($)", format=",.0f")],
    ).properties(title="Recaudación acumulada prevista", height=360)
)
# Leyenda común a los dos gráficos
st.markdown(" &nbsp;&nbsp; ".join(
    f'<span style="color:{COLORES[x]}; font-size:1.2em">●</span> {x}' for x in metodos), unsafe_allow_html=True)
c1, c2 = st.columns(2)
c1.altair_chart(estilo(semanal, tema), width="stretch")
c2.altair_chart(estilo(acumulado, tema), width="stretch")

with st.expander("Ver la tabla de la previsión"):
    tabla = prev.pivot(index="semana", columns="metodo", values="prevision")[[x for x in metodos if x in prev.metodo.unique()]]
    st.dataframe((tabla / 1e6).round(1).rename(columns=lambda c: f"{c} (M$)"), width="stretch")

# ------------------------------------------------------------------ validación
st.subheader("¿Qué método acierta más? Validación con las películas anteriores")
st.markdown("Cada película de la saga se predice con las demás partiendo de su semana 1 real. "
            "**MAPE** = error medio del total en valor absoluto; **sesgo** = si tiende a pasarse (+) o quedarse corto (−).")
res = r["resumen_validacion"].copy()
res["sesgo"] = res.sesgo.round(2) + 0.0  # evita que aparezca «-0 %»
st.dataframe(
    res.assign(metodo=lambda d: d.metodo + d.ganador.map({True: " ★", False: ""}))
       .drop(columns="ganador")
       .rename(columns={"metodo": "Método", "mape_total": "MAPE del total", "sesgo": "Sesgo",
                        "mape_semanal": "MAPE semanal", "pruebas": "Películas probadas"})
       .style.format({"MAPE del total": "{:.0%}", "Sesgo": "{:+.0%}", "MAPE semanal": "{:.0%}"}),
    hide_index=True, width="stretch",
)
with st.expander("Detalle por película"):
    det = r["validacion"].pivot(index="pelicula", columns="metodo", values="error_total")
    st.dataframe(det.style.format("{:+.0%}", na_rep="–"), width="stretch")
    st.caption("En «Comparables de temporada» cada película se prueba con las comparables de su propia temporada; "
               "si no hay ninguna en el catálogo, no se puede probar.")

# ------------------------------------------------------------------ curvas de referencia
st.subheader("Cómo cayeron las películas de referencia")
hist = r["historico"]
curvas = alt.Chart(hist).mark_line(strokeWidth=1.5, point=alt.OverlayMarkDef(size=20)).encode(
    x=alt.X("semana:Q", title="Semana en cartelera", axis=alt.Axis(tickMinStep=1)),
    y=alt.Y("retencion:Q", title="Recaudación respecto a la semana 1", scale=alt.Scale(type="log"),
            axis=alt.Axis(format="%")),
    color=alt.Color("grupo:N", scale=alt.Scale(domain=list(GRUPOS), range=list(GRUPOS.values())),
                    title="Grupo", legend=alt.Legend(orient="bottom")),
    detail="pelicula:N",
    tooltip=[alt.Tooltip("pelicula:N", title="Película"), alt.Tooltip("semana:Q", title="Semana"),
             alt.Tooltip("retencion:Q", title="Retención", format=".1%")],
).properties(height=380)
st.altair_chart(estilo(curvas, tema), width="stretch")

with st.expander("Proporción semana 1 / fin de semana de estreno"):
    st.dataframe(r["ratios"].style.format({"ratio": "{:.2f}"}), hide_index=True, width="stretch")
