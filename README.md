# 🎬 Predicción de taquilla por saga

¿Cuánto recaudará la próxima entrega de una saga en EE. UU.? Este proyecto lo estima **antes del estreno** combinando la previsión del primer fin de semana que publica la industria (*tracking*) con la forma en que cayeron, semana a semana, las películas anteriores de la saga y películas comparables estrenadas en la misma época del año.

Cada saga es un proyecto propio dentro del repositorio, y un **[dashboard en Streamlit](https://prediccion-taquilla-sagas.streamlit.app/)** permite elegir saga, escenario, temporada de comparables y método.

![Dashboard](docs/dashboard.png)

## Qué hace

1. **Separa el arranque de la caída.** El arranque sale del *tracking* (tres escenarios); la caída la aprenden los modelos.
2. **Compara cinco métodos:** retención media de la saga, ARIMA, regresión de la caída, comparables de temporada (Navidad, primavera/Semana Santa, verano…) y el modelo de difusión de Bass.
3. **Valida cuál acierta más** con *leave-one-out*: cada película anterior se predice con las demás y se mide el error (MAPE).
4. **Se actualiza tras el estreno** con las semanas reales.

## Sagas incluidas

| Película | Estreno | Escenario medio (estreno) | Método ganador en la validación | Previsión 12 semanas (escenario medio) |
|---|---|---|---|---|
| Dune: Part Three | 18/12/2026 | 87,5 M$ | ARIMA (15 % de error medio, 2 pruebas) | 308 M$ (rango de métodos: 288–315 M$) |
| Avengers: Doomsday | 18/12/2026 | 335 M$ | Comparables de temporada (8 % de error medio, 4 pruebas) | 1.182 M$ (rango de métodos: 973–1.182 M$) |

**Lección principal:** con la saga Avengers, los métodos basados en promedios de curvas (8–9 % de error) superan al ARIMA (20 %). ARIMA está pensado para series largas y supone una caída constante; la taquilla real cae mucho más en la semana 2 que después. Sin validación no lo habríamos sabido.

## Estructura

```
datos/        catálogo de películas y recaudación semanal (The Numbers)
sagas/<saga>/ config.yaml (escenarios, películas, temporada) + analisis.ipynb
taquilla/     código común: datos, modelos, validación, pipeline
resultados/   CSV con todas las previsiones (sirven también para Power BI)
app.py        dashboard de Streamlit
docs/         captura del dashboard
```

## Cómo usarlo

```bash
pip install -r requirements.txt
python -m taquilla.pipeline      # calcula todas las sagas y guarda resultados/
streamlit run app.py             # abre el dashboard
```

Para **añadir una saga nueva** sin tocar código: añade sus películas a `datos/`, copia una carpeta de `sagas/` y edita su `config.yaml`, y genera su notebook con `python herramientas/crear_notebook.py <saga>`.

## Fuentes

- Recaudación semanal y fines de semana de estreno: [The Numbers](https://www.the-numbers.com/) (consultado en diciembre de 2026).
- Previsiones de estreno: NRG (vía Deadline) y [Box Office Pro](https://www.boxofficepro.com/), noviembre de 2026.

## Autora

**Tania Adrianzen Acero** · Analista de datos especializada en cine y audiovisual.
