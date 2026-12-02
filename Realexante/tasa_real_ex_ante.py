"""
tasa_real_ex_ante.py
--------------------
Genera la gráfica de la tasa real ex ante de corto plazo de México
(PDF estático + HTML interactivo).

Metodología (nota de Banco de México):
    Tasa real ex ante = Objetivo de la tasa de interés interbancaria a un día
                        - Media de las expectativas de inflación a 12 meses
                          (Encuesta de los especialistas del sector privado).

Fuentes:
    * Histórico: Tabla.csv (descargado de Banxico) en esta misma carpeta.
    * Datos nuevos (posteriores al último dato del CSV): API SIE de Banxico
        - SF61745: Tasa objetivo (fondeo) de Banxico, diaria.
        - SR16773: Media de expectativas de inflación a 12 meses, mensual.

Uso:
    python tasa_real_ex_ante.py

El token de la API se toma de la variable de entorno BANXICO_TOKEN; si no
existe, se usa el valor de TOKEN_POR_DEFECTO.
"""

from __future__ import annotations

import os
import sys
import textwrap
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import requests

# ----------------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------------
CARPETA = Path(__file__).resolve().parent
CSV_HISTORICO = CARPETA / "Tabla.csv"
CSV_SALIDA = CARPETA / "tasa_real_ex_ante_datos.csv"
PDF_SALIDA = CARPETA / "tasa_real_ex_ante.pdf"
HTML_SALIDA = CARPETA / "tasa_real_ex_ante.html"

TOKEN_POR_DEFECTO = "d5e6c53011ad997e835f4c6b82cae2560697f2c679fb81bb725e109ccaac4430"
TOKEN = os.environ.get("BANXICO_TOKEN", TOKEN_POR_DEFECTO)

SERIE_FONDEO = "SF61745"        # Tasa objetivo de Banxico
SERIE_EXPECTATIVAS = "SR16773"  # Media expectativas de inflación 12 meses
URL_API = "https://www.banxico.org.mx/SieAPIRest/service/v1/series/{serie}/datos/{ini}/{fin}"

# Actualizaciones del intervalo de la tasa neutral real (nota de Banxico)
ACTUALIZACIONES_NEUTRAL = [pd.Timestamp("2019-08-28"), pd.Timestamp("2024-08-28")]

# Colores
AZUL = "#1f5fa8"
GRIS_BANDA = "#c9ced6"
GRIS_LINEA = "#5b6573"


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def leer_historico(ruta: Path = CSV_HISTORICO) -> pd.DataFrame:
    """Lee el CSV de Banxico (latin-1, 2 renglones de título y nota al final)."""
    df = pd.read_csv(ruta, encoding="latin-1", skiprows=2)
    df.columns = ["fecha", "tasa_real", "lim_inf", "lim_sup", "punto_medio"]
    df["fecha"] = pd.to_datetime(df["fecha"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["fecha"])  # quita la nota y renglones vacíos
    for c in ["tasa_real", "lim_inf", "lim_sup", "punto_medio"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("fecha").sort_index()


def consultar_serie(serie: str, inicio: date, fin: date) -> pd.Series:
    """Descarga una serie del SIE de Banxico y la regresa como pd.Series."""
    url = URL_API.format(serie=serie, ini=inicio.isoformat(), fin=fin.isoformat())
    r = requests.get(url, headers={"Bmx-Token": TOKEN}, timeout=30)
    payload = r.json()
    if "error" in payload:
        raise RuntimeError(f"API Banxico ({serie}): {payload['error'].get('mensaje')}")
    r.raise_for_status()

    datos = payload["bmx"]["series"][0].get("datos", []) or []
    s = pd.Series(
        {
            pd.to_datetime(d["fecha"], format="%d/%m/%Y"): pd.to_numeric(
                d["dato"].replace(",", ""), errors="coerce"
            )
            for d in datos
        },
        name=serie,
        dtype=float,
    )
    return s.dropna().sort_index()


def datos_nuevos_api(ultima_fecha: pd.Timestamp, intervalo: pd.Series) -> pd.DataFrame:
    """Construye la tasa real ex ante para fechas posteriores a `ultima_fecha`."""
    hoy = date.today()
    inicio = (ultima_fecha + pd.Timedelta(days=1)).date()
    if inicio > hoy:
        return pd.DataFrame()

    # Expectativas: se piden ~14 meses atrás para tener el último dato vigente.
    fondeo = consultar_serie(SERIE_FONDEO, inicio, hoy)
    expect = consultar_serie(
        SERIE_EXPECTATIVAS, (ultima_fecha - pd.DateOffset(months=14)).date(), hoy
    )
    if fondeo.empty or expect.empty:
        return pd.DataFrame()

    # La API publica la tasa objetivo también en fines de semana; el CSV de
    # Banxico solo trae días hábiles (lunes a viernes), así que se filtran.
    fondeo = fondeo[fondeo.index.dayofweek < 5]
    if fondeo.empty:
        return pd.DataFrame()

    # Cada día hábil usa la última encuesta disponible (relleno hacia adelante).
    fechas = fondeo.index
    expect_diaria = expect.reindex(expect.index.union(fechas)).ffill().reindex(fechas)

    nuevo = pd.DataFrame(index=fechas)
    nuevo["tasa_real"] = (fondeo - expect_diaria).round(2)
    nuevo["lim_inf"] = intervalo["lim_inf"]
    nuevo["lim_sup"] = intervalo["lim_sup"]
    nuevo["punto_medio"] = intervalo["punto_medio"]
    nuevo.index.name = "fecha"
    return nuevo.dropna(subset=["tasa_real"])


def construir_serie() -> pd.DataFrame:
    hist = leer_historico()
    ultimo_intervalo = hist[["lim_inf", "lim_sup", "punto_medio"]].iloc[-1]
    try:
        nuevo = datos_nuevos_api(hist.index.max(), ultimo_intervalo)
        if not nuevo.empty:
            print(f"API Banxico: {len(nuevo)} observaciones nuevas "
                  f"({nuevo.index.min():%d/%m/%Y} - {nuevo.index.max():%d/%m/%Y}).")
        else:
            print("API Banxico: no hay datos nuevos posteriores al CSV.")
    except Exception as e:  # noqa: BLE001 - se continúa con el histórico
        print(f"Aviso: no se pudieron obtener datos de la API ({e}). "
              "Se grafica solo el histórico.", file=sys.stderr)
        nuevo = pd.DataFrame()

    df = pd.concat([hist, nuevo]) if not nuevo.empty else hist
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df["fuente"] = "CSV Banxico"
    if not nuevo.empty:
        df.loc[nuevo.index, "fuente"] = "API SIE Banxico"
    return df


# ----------------------------------------------------------------------------
# Gráficas
# ----------------------------------------------------------------------------
TITULO = "Tasa real ex ante de corto plazo e intervalo estimado para la tasa neutral real"
NOTA = (
    "Nota: la tasa real ex ante se calcula como la diferencia entre el objetivo de la tasa de interés "
    "interbancaria a un día y la media de las expectativas de inflación a 12 meses de la Encuesta de "
    "especialistas del sector privado.\nLa banda sombreada es el intervalo estimado de la tasa neutral real "
    "de largo plazo y la línea punteada su punto medio; las líneas verticales marcan sus actualizaciones "
    "(28/08/2019 y 28/08/2024).\nFuente: elaboración propia con datos de Banco de México (SIE)."
)


# Misma nota en renglones cortos para que no se corte en pantallas angostas.
NOTA_HTML = "<br>".join(textwrap.wrap(NOTA.replace("\n", " "), width=125))


def grafica_pdf(df: pd.DataFrame, ruta: Path = PDF_SALIDA) -> None:
    fig, ax = plt.subplots(figsize=(11.69, 6.5))  # A4 horizontal aprox.

    ax.fill_between(df.index, df["lim_inf"], df["lim_sup"], step="post",
                    color=GRIS_BANDA, alpha=0.6, linewidth=0, label="Intervalo tasa neutral real")
    ax.plot(df.index, df["punto_medio"], color=GRIS_LINEA, linestyle="--",
            linewidth=1.2, label="Punto medio tasa neutral")
    ax.plot(df.index, df["tasa_real"], color=AZUL, linewidth=2, label="Tasa real ex ante")
    for f in ACTUALIZACIONES_NEUTRAL:
        ax.axvline(f, color=GRIS_LINEA, linewidth=0.8, linestyle=":")
    ax.axhline(0, color="black", linewidth=0.6)

    ult = df.iloc[-1]
    ax.annotate(f"{ult['tasa_real']:.2f}%\n{df.index[-1]:%d/%m/%Y}",
                xy=(df.index[-1], ult["tasa_real"]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color=AZUL)

    ax.set_title(TITULO, fontsize=13, loc="left", fontweight="bold")
    ax.set_ylabel("Por ciento anual")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.margins(x=0.01)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=3)

    fig.text(0.01, 0.01, NOTA, fontsize=7, color="#444", ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(ruta)
    plt.close(fig)


def grafica_html(df: pd.DataFrame, ruta: Path = HTML_SALIDA) -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["lim_sup"], line=dict(width=0, shape="hv"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=df.index, y=df["lim_inf"], line=dict(width=0, shape="hv"),
                             fill="tonexty", fillcolor="rgba(201,206,214,0.6)",
                             name="Intervalo tasa neutral real",
                             customdata=df[["lim_sup"]].values,
                             hovertemplate="Intervalo neutral: %{y:.2f}% – %{customdata[0]:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=df.index, y=df["punto_medio"], name="Punto medio tasa neutral",
                             line=dict(color=GRIS_LINEA, dash="dash", width=1.2, shape="hv"),
                             hovertemplate="Punto medio: %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=df.index, y=df["tasa_real"], name="Tasa real ex ante",
                             line=dict(color=AZUL, width=2),
                             customdata=df[["fuente"]].values,
                             hovertemplate="<b>Tasa real ex ante: %{y:.2f}%</b><br>"
                                           "Fuente: %{customdata[0]}<extra></extra>"))
    for f in ACTUALIZACIONES_NEUTRAL:
        fig.add_vline(x=f, line=dict(color=GRIS_LINEA, width=1, dash="dot"))
    fig.add_hline(y=0, line=dict(color="black", width=0.6))

    fig.update_layout(
        title=dict(text=f"<b>{TITULO}</b><br><sup>Por ciento anual · último dato: "
                        f"{df['tasa_real'].iloc[-1]:.2f}% ({df.index[-1]:%d/%m/%Y})</sup>", x=0.01),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"),
        yaxis=dict(title="Por ciento anual", ticksuffix="%"),
        xaxis=dict(
            rangeslider=dict(visible=True),
            # Botones a la derecha para no encimarse con la leyenda (izquierda)
            rangeselector=dict(x=1, xanchor="right", y=1.02, yanchor="bottom", buttons=[
                dict(count=1, label="1A", step="year", stepmode="backward"),
                dict(count=5, label="5A", step="year", stepmode="backward"),
                dict(count=10, label="10A", step="year", stepmode="backward"),
                dict(step="all", label="Todo"),
            ]),
        ),
        margin=dict(t=110, b=140),
        annotations=[dict(text=NOTA_HTML, xref="paper", yref="paper",
                          x=0, y=-0.32, yanchor="top", showarrow=False, align="left",
                          font=dict(size=10, color="#444"))],
    )
    fig.write_html(ruta, include_plotlyjs=True, full_html=True)


# ----------------------------------------------------------------------------
def main() -> None:
    df = construir_serie()
    df.to_csv(CSV_SALIDA, float_format="%.2f", date_format="%d/%m/%Y")
    grafica_pdf(df)
    grafica_html(df)
    print(f"Datos: {CSV_SALIDA.name}  ({df.index.min():%d/%m/%Y} - {df.index.max():%d/%m/%Y})")
    print(f"PDF:   {PDF_SALIDA.name}")
    print(f"HTML:  {HTML_SALIDA.name}")


if __name__ == "__main__":
    main()
