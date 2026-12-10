"""Validación leave-one-out: ¿qué método habría acertado más con las películas que ya conocemos?

Para cada película de la saga hacemos como si no existiera, la predecimos con las demás
(y con las comparables de SU temporada) partiendo de su semana 1 real, y comparamos el total
previsto con el real.
"""
import numpy as np
import pandas as pd

from . import datos
from .modelos import METODOS


def validar(cfg, semanal, catalogo):
    saga = datos.peliculas_saga(cfg, semanal)
    filas = []
    for objetivo in saga:
        real = semanal[semanal.pelicula == objetivo].sort_values("semana").recaudacion.values
        h = min(len(real), cfg["horizonte"])
        otras = [p for p in saga if p != objetivo]
        temporada = datos.temporada_de(catalogo.set_index("pelicula").loc[objetivo, "fecha_estreno"])
        comps = datos.peliculas_comparables(temporada, catalogo, excluir=saga)
        for nombre, m in METODOS.items():
            pelis_ref = otras if m["usa"] == "saga" else comps
            if not pelis_ref:
                continue
            ref = semanal[semanal.pelicula.isin(pelis_ref)]
            prev = m["funcion"](ref, real[:1], h).prevision.values
            filas.append({
                "pelicula": objetivo,
                "metodo": nombre,
                "semanas": h,
                "referencias": len(pelis_ref),
                "temporada_comparables": temporada if m["usa"] == "comparables" else "",
                "real": real[:h].sum(),
                "previsto": prev.sum(),
                "error_total": prev.sum() / real[:h].sum() - 1,
                # MAPE semanal: error medio de cada semana a partir de la 2 (la 1 es conocida)
                "mape_semanal": np.mean(np.abs(prev[1:] / real[1:h] - 1)),
            })
    return pd.DataFrame(filas)


def resumir(detalle):
    """Error absoluto medio del total (MAPE) por método. Gana el menor."""
    r = (detalle.assign(error_abs=detalle.error_total.abs())
         .groupby("metodo")
         .agg(mape_total=("error_abs", "mean"), sesgo=("error_total", "mean"),
              mape_semanal=("mape_semanal", "mean"), pruebas=("pelicula", "count"))
         .sort_values("mape_total"))
    r["ganador"] = False
    r.iloc[0, r.columns.get_loc("ganador")] = True
    return r.reset_index()
