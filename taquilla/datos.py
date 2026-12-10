"""Carga de datos, temporadas y configuración de cada saga."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"
SAGAS = RAIZ / "sagas"

# Temporadas de estreno en EE. UU. (por mes de estreno).
# Puedes cambiar los meses o añadir temporadas nuevas: el resto del código se adapta solo.
TEMPORADAS = {
    "navidad": {"meses": [11, 12], "descripcion": "Acción de Gracias y Navidad (noviembre-diciembre)"},
    "invierno": {"meses": [1, 2], "descripcion": "Enero-febrero, temporada baja"},
    "primavera": {"meses": [3, 4, 5], "descripcion": "Spring break, Semana Santa y arranque de los blockbusters (marzo-mayo)"},
    "verano": {"meses": [6, 7, 8], "descripcion": "Verano boreal (junio-agosto)"},
    "otono": {"meses": [9, 10], "descripcion": "Septiembre-octubre"},
}


def temporada_de(fecha):
    mes = pd.Timestamp(fecha).month
    for nombre, t in TEMPORADAS.items():
        if mes in t["meses"]:
            return nombre
    raise ValueError(f"Ningún mes asignado a {mes}")


def cargar_catalogo():
    cat = pd.read_csv(DATOS / "catalogo_peliculas.csv", parse_dates=["fecha_estreno"]).fillna({"saga": "", "nota": ""})
    cat["temporada"] = cat.fecha_estreno.map(temporada_de)
    return cat


def cargar_semanal():
    """Recaudación semanal de todas las películas, recortada a sus semanas útiles, con la retención calculada."""
    cat = cargar_catalogo().set_index("pelicula")
    s = pd.read_csv(DATOS / "semanal_eeuu.csv", parse_dates=["inicio_semana"])
    faltan = set(s.pelicula) - set(cat.index)
    if faltan:
        raise ValueError(f"Películas en semanal_eeuu.csv que no están en el catálogo: {faltan}")
    s = s[s.semana <= s.pelicula.map(cat.semanas_modelo)].sort_values(["pelicula", "semana"]).copy()
    s["retencion"] = s.recaudacion / s.groupby("pelicula").recaudacion.transform("first")
    s["log_retencion"] = np.log(s.retencion)
    return s


def listar_sagas():
    return sorted(p.name for p in SAGAS.iterdir() if (p / "config.yaml").exists())


def cargar_config(saga):
    with open(SAGAS / saga / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["id"] = saga
    cfg.setdefault("horizonte", 12)
    cfg.setdefault("temporada_comparables", "auto")
    cfg.setdefault("ratio_semana1", "comparables")
    cfg.setdefault("excluir", [])
    if cfg["temporada_comparables"] == "auto":
        cfg["temporada_comparables"] = temporada_de(cfg["fecha_estreno"])
    return cfg


def peliculas_saga(cfg, semanal):
    pelis = [p for p in cfg["peliculas_saga"] if p not in cfg["excluir"]]
    faltan = set(pelis) - set(semanal.pelicula)
    if faltan:
        raise ValueError(f"Faltan datos semanales de: {faltan}")
    return pelis


def peliculas_comparables(temporada, catalogo, excluir=()):
    """Películas del catálogo estrenadas en esa temporada, sin las de la saga que estamos prediciendo."""
    c = catalogo[(catalogo.temporada == temporada) & ~catalogo.pelicula.isin(excluir)]
    return c.sort_values("fecha_estreno").pelicula.tolist()


def ratio_semana1(peliculas, semanal, catalogo):
    """Semana 1 completa (viernes-jueves) / fin de semana de estreno (viernes-domingo), por película."""
    s1 = semanal[semanal.semana == 1].set_index("pelicula").recaudacion
    finde = catalogo.set_index("pelicula").fin_de_semana_estreno
    return (s1 / finde).reindex(peliculas)
