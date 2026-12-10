"""Los cinco métodos de previsión.

Todos tienen la misma forma:

    metodo(ref, observado, horizonte) -> DataFrame(semana, prevision, ic_inf, ic_sup)

- ref: recaudación semanal de las películas de referencia (salida de datos.cargar_semanal filtrada)
- observado: lista con las semanas conocidas de la película nueva. Antes del estreno es solo
  la semana 1 estimada a partir del tracking; después, las semanas reales.
- horizonte: número de semanas a prever (incluidas las observadas)

Las bandas (ic_inf, ic_sup) son intervalos del 80 %. Solo los métodos estadísticos (ARIMA y
regresión) las tienen; en el resto quedan vacías.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import least_squares
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ALPHA = 0.2  # intervalos del 80 %


# --------------------------------------------------------------------------- utilidades
def _tabla(semanas, prevision, inf=None, sup=None):
    n = len(semanas)
    return pd.DataFrame({
        "semana": semanas,
        "prevision": prevision,
        "ic_inf": inf if inf is not None else np.full(n, np.nan),
        "ic_sup": sup if sup is not None else np.full(n, np.nan),
    })


def _desde_curva(curva, observado, horizonte, curva_inf=None, curva_sup=None):
    """Convierte una curva de retención (r_1 = 1) en recaudación.

    Se ancla en la última semana observada: si conocemos k semanas, la semana t se estima como
    observado[k] * r_t / r_k. Así la previsión se corrige sola cuando llegan datos reales.
    """
    observado = np.asarray(observado, dtype=float)
    k = len(observado)
    semanas = np.arange(1, horizonte + 1)
    ancla = observado[-1] / curva[k - 1]
    prev = np.r_[observado, ancla * curva[k:horizonte]]
    inf = sup = None
    if curva_inf is not None:
        inf = np.r_[observado, ancla * curva_inf[k:horizonte]]
        sup = np.r_[observado, ancla * curva_sup[k:horizonte]]
    return _tabla(semanas, prev, inf, sup)


def _matriz_retencion(ref, horizonte):
    """Tabla semana x película con la retención; las semanas que faltan se dejan vacías."""
    return ref.pivot(index="semana", columns="pelicula", values="retencion").reindex(range(1, horizonte + 1))


# --------------------------------------------------------------------------- A · retención media
def curva_retencion_media(ref, horizonte):
    """Media geométrica de la retención de cada semana.

    Usamos la media geométrica (media de los logaritmos) porque las retenciones son proporciones
    multiplicativas: una película que conserva el 50 % y otra el 12,5 % tienen una media
    geométrica del 25 %, que respeta mejor la forma de la caída que la media aritmética (31 %).
    Si en alguna semana no queda ninguna película con datos, se repite la caída media anterior.
    """
    tabla = _matriz_retencion(ref, horizonte)
    log_media = np.log(tabla).mean(axis=1)
    caidas = log_media.diff()
    for t in range(2, horizonte + 1):
        if np.isnan(log_media[t]):
            log_media[t] = log_media[t - 1] + np.nanmean(caidas.values[-3:])
    return np.exp(log_media.values)


def retencion_media(ref, observado, horizonte):
    return _desde_curva(curva_retencion_media(ref, horizonte), observado, horizonte)


# --------------------------------------------------------------------------- B · ARIMA
ORDENES_ARIMA = [(0, 1, 0), (1, 1, 0), (0, 1, 1)]


def ajustar_arima(serie):
    """Ajusta los órdenes candidatos sobre log(recaudación) y se queda con el de menor AIC."""
    y = np.log(np.asarray(serie, dtype=float))
    ajustes = {o: SARIMAX(y, order=o, trend="c").fit(disp=False) for o in ORDENES_ARIMA}
    mejor = min(ajustes, key=lambda o: ajustes[o].aic)
    return mejor, ajustes[mejor]


def arima(ref, observado, horizonte):
    """Un ARIMA por película de referencia; sus parámetros se aplican a la película nueva.

    La previsión final es la media (en logaritmos) de todas; la banda es la envolvente de sus
    intervalos del 80 %.
    """
    observado = np.asarray(observado, dtype=float)
    pasos = horizonte - len(observado)
    medias, infs, sups = [], [], []
    for _, d in ref.groupby("pelicula"):
        _, res = ajustar_arima(d.sort_values("semana").recaudacion)
        fc = res.apply(np.log(observado)).get_forecast(pasos)
        ic = fc.conf_int(alpha=ALPHA)
        medias.append(fc.predicted_mean)
        infs.append(ic[:, 0])
        sups.append(ic[:, 1])
    prev = np.exp(np.mean(medias, axis=0))
    inf = np.exp(np.min(infs, axis=0))
    sup = np.exp(np.max(sups, axis=0))
    semanas = np.arange(1, horizonte + 1)
    return _tabla(semanas, np.r_[observado, prev], np.r_[observado, inf], np.r_[observado, sup])


# --------------------------------------------------------------------------- C · regresión de la caída
def _variables_regresion(semanas):
    t = np.asarray(semanas, dtype=float)
    return pd.DataFrame({
        "golpe_semana2": (t >= 2).astype(float),  # caída extra al pasar del estreno a la semana 2
        "semanas": t - 1,                          # caída constante por semana
        "semanas2": (t - 1) ** 2,                  # la caída se suaviza (o acelera) con el tiempo
    })


def ajustar_regresion(ref):
    """OLS sin constante: log(retención) = b1·golpe_semana2 + b2·(t-1) + b3·(t-1)².

    No lleva constante porque en la semana 1 la retención es 1 y su logaritmo es 0.
    Se ajusta con todas las películas de referencia a la vez (regresión conjunta o *pooled*).
    """
    d = ref[ref.semana >= 2]
    return sm.OLS(d.log_retencion.values, _variables_regresion(d.semana)).fit()


def regresion_caida(ref, observado, horizonte):
    res = ajustar_regresion(ref)
    semanas = np.arange(1, horizonte + 1)
    X = _variables_regresion(semanas)
    pred = res.get_prediction(X).summary_frame(alpha=ALPHA)
    curva = np.exp(pred["mean"].values)
    inf = np.exp(pred["obs_ci_lower"].values)
    sup = np.exp(pred["obs_ci_upper"].values)
    curva[0] = inf[0] = sup[0] = 1.0
    return _desde_curva(curva, observado, horizonte, inf, sup)


# --------------------------------------------------------------------------- D · comparables de temporada
def comparables(ref_comparables, observado, horizonte):
    """Igual que la retención media, pero con películas de otras sagas estrenadas en la misma temporada."""
    if ref_comparables.empty:
        return _tabla(np.arange(1, horizonte + 1), np.full(horizonte, np.nan))
    return retencion_media(ref_comparables, observado, horizonte)


# --------------------------------------------------------------------------- E · modelo de Bass
def bass_acumulado(t, p, q):
    """Proporción acumulada de espectadores que ya han visto la película en el instante t."""
    e = np.exp(-(p + q) * t)
    return (1 - e) / (1 + (q / p) * e)


def curva_bass(p, q, horizonte):
    t = np.arange(0, horizonte + 1)
    semanal = np.diff(bass_acumulado(t, p, q))
    return semanal / semanal[0]


def ajustar_bass(ref):
    """Busca p (innovación) y q (imitación) que mejor reproducen la retención de las películas de referencia."""
    semanas = ref.semana.values
    obs = ref.log_retencion.values
    hmax = int(semanas.max())

    def residuos(theta):
        p, q = np.exp(theta)
        return np.log(curva_bass(p, q, hmax))[semanas - 1] - obs

    sol = least_squares(residuos, x0=np.log([0.4, 0.05]), bounds=(np.log([1e-4, 1e-6]), np.log([5, 5])))
    p, q = np.exp(sol.x)
    return p, q


def bass(ref, observado, horizonte):
    p, q = ajustar_bass(ref)
    return _desde_curva(curva_bass(p, q, horizonte), observado, horizonte)


# --------------------------------------------------------------------------- registro
METODOS = {
    "Retención media": {"funcion": retencion_media, "usa": "saga"},
    "ARIMA": {"funcion": arima, "usa": "saga"},
    "Regresión de caída": {"funcion": regresion_caida, "usa": "saga"},
    "Comparables de temporada": {"funcion": comparables, "usa": "comparables"},
    "Bass": {"funcion": bass, "usa": "saga"},
}
