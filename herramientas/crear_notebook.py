"""Crea (o regenera) el notebook de análisis de una saga a partir de una plantilla común.

Uso:  python herramientas/crear_notebook.py dune
"""
import sys
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def crear(saga):
    celdas = [
        md("# Análisis de la saga\n\nEste notebook ejecuta todo el proceso para la saga y explica cada resultado. "
                      "Para cambiar escenarios, temporada de comparables o películas, edita `config.yaml` de esta carpeta y vuelve a ejecutar."),
        code(f'''import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))   # para poder importar el paquete taquilla

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from taquilla import datos, modelos
from taquilla.pipeline import ejecutar_saga

SAGA = "{saga}"
pd.options.display.float_format = "{{:,.2f}}".format
COLORES = {{"Retención media": "#257de0", "ARIMA": "#f47230", "Regresión de caída": "#00b894",
            "Comparables de temporada": "#f2a600", "Bass": "#ee7fac"}}
plt.rcParams.update({{"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "figure.dpi": 110, "lines.linewidth": 2}})
millones = FuncFormatter(lambda x, _: f"{{x / 1e6:,.0f}} M$" if x >= 1e6 else f"{{x / 1e6:,.1f}} M$")

r = ejecutar_saga(SAGA)
cfg = r["config"]
print(f"Película a predecir: {{cfg['pelicula_nueva']}} · estreno {{cfg['fecha_estreno']}}")
print(f"Saga: {{r['saga']}}")
print(f"Comparables de {{cfg['temporada_comparables']}}: {{r['comparables']}}")'''),

        md("## Paso 1 · Los datos y la retención\n\nRetención = recaudación de la semana *t* / recaudación de la semana 1. "
           "El eje es logarítmico: una caída semanal constante se ve como una recta."),
        code('''h = r["historico"]
fig, ax = plt.subplots(figsize=(10, 5))
for (p, g), d in h.groupby(["pelicula", "grupo"]):
    ax.plot(d.semana, d.retencion, color="#257de0" if g == "saga" else "#b0b0b0",
            lw=2 if g == "saga" else 1.2, marker="o", ms=3, zorder=3 if g == "saga" else 2)
ax.set_yscale("log"); ax.set_xlabel("Semana en cartelera"); ax.set_ylabel("Retención")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1%}" if v < 0.01 else f"{v:.0%}"))
ax.set_title("Azul: películas de la saga · Gris: comparables de la temporada", loc="left")
plt.show()

h[h.grupo == "saga"].pivot(index="semana", columns="pelicula", values="retencion").style.format("{:.1%}", na_rep="")'''),

        md("## Paso 2 · Del fin de semana a la semana 1\n\nEl *tracking* predice el fin de semana; los modelos trabajan con semanas completas (viernes-jueves)."),
        code('''display(r["ratios"].style.format({"ratio": "{:.2f}"}))
print(f"Ratio usado: {r['ratio']:.2f} ({r['origen_ratio']})")'''),

        md("## Paso 3 · Qué ha aprendido cada método\n\n"
           "- **ARIMA**: orden elegido por AIC para cada película.\n"
           "- **Regresión de caída**: coeficientes de `log(retención) = b1·golpe_semana2 + b2·(t−1) + b3·(t−1)²`.\n"
           "- **Bass**: coeficientes *p* (innovación) y *q* (imitación)."),
        code('''saga_sem = datos.cargar_semanal().query("pelicula in @r['saga']")

ordenes = {p: modelos.ajustar_arima(d.sort_values("semana").recaudacion)[0] for p, d in saga_sem.groupby("pelicula")}
print("ARIMA, orden elegido por película:", ordenes)

reg = modelos.ajustar_regresion(saga_sem)
print("\\nRegresión de caída")
print(reg.summary().tables[1])
print(f"R² = {reg.rsquared:.3f}")
b1, b2, b3 = reg.params
print(f"Lectura: la semana 2 cae un {1 - np.exp(b1 + b2 + b3):.0%} respecto a la 1; "
      f"de la semana 2 a la 3 cae un {1 - np.exp(b2 + 3 * b3):.0%}, y a partir de ahí la caída "
      f"{'se acelera' if b3 < 0 else 'se suaviza'} poco a poco (b3 = {b3:+.3f}).")

p, q = modelos.ajustar_bass(saga_sem)
print(f"\\nBass: p = {p:.3f}, q = {q:.4f} → {'casi todo innovación: película de estreno' if q < p / 10 else 'hay boca a boca'}")'''),

        md("## Paso 4 · Validación: ¿qué método acierta más?\n\n"
           "Cada película de la saga se predice con las demás partiendo de su semana 1 real (*leave-one-out*). "
           "Gana el método con menor **MAPE del total**."),
        code('''display(r["resumen_validacion"].style.format({"mape_total": "{:.0%}", "sesgo": "{:+.0%}", "mape_semanal": "{:.0%}"}))
r["validacion"].pivot(index="pelicula", columns="metodo", values="error_total").style.format("{:+.0%}", na_rep="–")'''),

        md("## Paso 5 · Previsión por escenarios"),
        code('''t = r["totales"].pivot(index="escenario", columns="metodo", values="total").reindex(list(dict.fromkeys(r["totales"].escenario)))
display((t / 1e6).round(0))
print(f"Método ganador en la validación: {r['ganador']}")'''),
        code('''esc = list(cfg["escenarios"])[len(cfg["escenarios"]) // 2]
d = r["previsiones"].query("escenario == @esc")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
for met, g in d.groupby("metodo", sort=False):
    a1.plot(g.semana, g.prevision, color=COLORES[met], marker="o", ms=3, label=met)
    if g.ic_inf.notna().any():
        a1.fill_between(g.semana, g.ic_inf, g.ic_sup, color=COLORES[met], alpha=0.08, lw=0)
    a2.plot(g.semana, g.prevision.cumsum(), color=COLORES[met], marker="o", ms=3, label=met)
a1.set_yscale("log"); a1.yaxis.set_major_formatter(millones); a1.set_title("Semanal", loc="left")
a2.yaxis.set_major_formatter(millones); a2.set_ylim(bottom=0); a2.set_title("Acumulada", loc="left")
for a in (a1, a2): a.set_xlabel("Semana en cartelera")
a2.legend(frameon=False)
fig.suptitle(f"{cfg['pelicula_nueva']} · escenario {esc}", x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()'''),

        md("## Paso 6 · Conclusiones\n\nEscribe aquí tu lectura: qué método ganó, por qué crees que ganó, "
           "qué dice la temporada y qué limitaciones ves. Tras el estreno, añade las semanas reales a `semanas_reales` "
           "en `config.yaml` y compara."),
    ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = celdas
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    destino = RAIZ / "sagas" / saga / "analisis.ipynb"
    nbf.write(nb, destino)
    print(f"Creado {destino}")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        crear(s)
