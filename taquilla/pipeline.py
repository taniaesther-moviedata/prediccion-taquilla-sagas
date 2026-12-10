"""Ejecuta una saga de principio a fin y, desde la terminal, todas las sagas.

Uso:
    python -m taquilla.pipeline            # todas las sagas
    python -m taquilla.pipeline dune       # solo una
"""
import sys

import numpy as np
import pandas as pd

from . import datos, validacion
from .datos import RAIZ
from .modelos import METODOS


def elegir_ratio(cfg, saga, comps, semanal, catalogo):
    """Proporción semana 1 / fin de semana de estreno que usaremos para la película nueva."""
    opcion = cfg["ratio_semana1"]
    if isinstance(opcion, (int, float)):
        return float(opcion), "valor fijo del config"
    if opcion == "comparables" and comps:
        # Mediana: Aquaman, por ejemplo, tiene un ratio muy alto porque su semana 1 incluía Navidad
        return float(datos.ratio_semana1(comps, semanal, catalogo).median()), f"mediana de las comparables de {cfg['temporada_comparables']}"
    return float(datos.ratio_semana1(saga, semanal, catalogo).mean()), "media de la saga"


def ejecutar_saga(saga_id, temporada=None, ratio_semana1=None):
    cfg = datos.cargar_config(saga_id)
    if temporada:
        cfg["temporada_comparables"] = temporada
    if ratio_semana1 is not None:
        cfg["ratio_semana1"] = ratio_semana1

    catalogo = datos.cargar_catalogo()
    semanal = datos.cargar_semanal()
    saga = datos.peliculas_saga(cfg, semanal)
    comps = datos.peliculas_comparables(cfg["temporada_comparables"], catalogo, excluir=saga)
    ratio, origen_ratio = elegir_ratio(cfg, saga, comps, semanal, catalogo)
    H = cfg["horizonte"]

    ref = {"saga": semanal[semanal.pelicula.isin(saga)], "comparables": semanal[semanal.pelicula.isin(comps)]}

    escenarios = {n: [v * ratio] for n, v in cfg["escenarios"].items()}
    reales = cfg.get("semanas_reales") or []
    if reales:
        escenarios["Con datos reales"] = list(reales)

    filas = []
    for esc, observado in escenarios.items():
        for nombre, m in METODOS.items():
            r = ref[m["usa"]]
            if r.empty:
                continue
            t = m["funcion"](r, observado, H)
            t.insert(0, "metodo", nombre)
            t.insert(0, "escenario", esc)
            t["observado"] = t.semana <= len(observado)
            filas.append(t)
    previsiones = pd.concat(filas, ignore_index=True)
    previsiones.insert(0, "saga", cfg["nombre"])

    detalle = validacion.validar(cfg, semanal, catalogo)
    resumen = validacion.resumir(detalle)

    totales = (previsiones.groupby(["escenario", "metodo"], sort=False)
               .agg(total=("prevision", "sum"), ic_inf=("ic_inf", "sum"), ic_sup=("ic_sup", "sum"))
               .reset_index())
    totales.loc[totales.metodo.isin(["Retención media", "Comparables de temporada", "Bass"]), ["ic_inf", "ic_sup"]] = np.nan

    return {
        "config": cfg,
        "saga": saga,
        "comparables": comps,
        "ratio": ratio,
        "origen_ratio": origen_ratio,
        "ratios": pd.DataFrame({
            "pelicula": saga + comps,
            "grupo": ["saga"] * len(saga) + ["comparable"] * len(comps),
            "ratio": datos.ratio_semana1(saga + comps, semanal, catalogo).values,
        }),
        "historico": semanal[semanal.pelicula.isin(saga + comps)].assign(
            grupo=lambda d: np.where(d.pelicula.isin(saga), "saga", "comparable")),
        "previsiones": previsiones,
        "totales": totales,
        "validacion": detalle,
        "resumen_validacion": resumen,
        "ganador": resumen.iloc[0].metodo,
    }


def main(sagas=None):
    sagas = sagas or datos.listar_sagas()
    salida = RAIZ / "resultados"
    salida.mkdir(exist_ok=True)
    prev, val, res = [], [], []
    for s in sagas:
        r = ejecutar_saga(s)
        prev.append(r["previsiones"])
        val.append(r["validacion"].assign(saga=r["config"]["nombre"]))
        res.append(r["resumen_validacion"].assign(saga=r["config"]["nombre"]))
        t = r["totales"]
        medio = t[t.escenario == list(r["config"]["escenarios"])[len(r["config"]["escenarios"]) // 2]]
        print(f"\n== {r['config']['pelicula_nueva']} ==")
        print(f"Comparables ({r['config']['temporada_comparables']}): {len(r['comparables'])} · ratio semana 1: {r['ratio']:.2f} ({r['origen_ratio']})")
        print(f"Método ganador en la validación: {r['ganador']}")
        print((medio.set_index("metodo").total / 1e6).round(0).to_string())
    pd.concat(prev).to_csv(salida / "predicciones.csv", index=False)
    pd.concat(val).to_csv(salida / "validacion.csv", index=False)
    pd.concat(res).to_csv(salida / "resumen_validacion.csv", index=False)
    print(f"\nResultados guardados en {salida}")


if __name__ == "__main__":
    main(sys.argv[1:])
