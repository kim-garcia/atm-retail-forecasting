import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

file = "retiros_atm.xlsx"


# Bring "tabla de hechos" and other one dimensions

fact = pd.read_excel(file, sheet_name="H7-TablaHechos")

trx_dim = pd.read_excel(file, sheet_name="H6-TipoTransacciones")
resp_dim = pd.read_excel(file, sheet_name="H4-Respuesta")
msg_dim = pd.read_excel(file, sheet_name="H5-Mensajes")

# Rename tabs & tables
trx_dim = trx_dim.rename(columns={"DESCRIPCION": "TRX_DESC"})
resp_dim = resp_dim.rename(columns={"DESCRIPCIÓN": "RESPUESTA_DESC"})
msg_dim = msg_dim.rename(columns={"DESCRIPCION": "MENSAJE_DESC"})

# Merging data types to int for proper merging
fact["TRX"] = fact["TRX"].astype(int)
trx_dim["IDTRX"] = trx_dim["IDTRX"].astype(int)

fact["RESPUESTA"] = fact["RESPUESTA"].astype(int)
resp_dim["RESPUESTA"] = resp_dim["RESPUESTA"].astype(int)

fact["MENSAJE"] = fact["MENSAJE"].astype(int)
msg_dim["MENSAJE"] = msg_dim["MENSAJE"].astype(int)

#Merge steps
fact = fact.merge(trx_dim, left_on="TRX", right_on="IDTRX", how="left")
fact = fact.merge(resp_dim, on="RESPUESTA", how="left")
fact = fact.merge(msg_dim, on="MENSAJE", how="left")


# Dates construction

fact["FECHA"] = pd.to_datetime(
    dict(year=fact["AÑO"], month=fact["MES"], day=fact["DIA"])
)

#Filtering "RETIROS APROBADOS"
df_retiros = fact[
    (fact["TRX_DESC"] == "RETIRO") &
    (fact["RESPUESTA_DESC"] == "APROBADO")
].copy()

print("Total retiros aprobados:", len(df_retiros))

if df_retiros.empty:
    print("⚠ No hay retiros aprobados después del filtro. Revisa TRX_DESC y RESPUESTA_DESC.")
    exit()

# Monthly aggregation

df_retiros = df_retiros.sort_values("FECHA")
df_retiros = df_retiros.set_index("FECHA")

df_mensual = (
    df_retiros
    .resample("ME")
    .agg(
        cantidad_retiros=("TRX", "count"),
        monto_total=("MONTO", "sum")
    )
    .reset_index()
)

df_mensual["ticket_promedio"] = df_mensual["monto_total"] / df_mensual["cantidad_retiros"]


# 10 Terminals with Highest Withdrawal Amounts

top10_terminales = (
    df_retiros
    .groupby("TERMINAL")
    .agg(
        monto_total=("MONTO", "sum"),
        cantidad=("TRX", "count")
    )
    .sort_values("monto_total", ascending=False)
    .head(10)
    .reset_index()
)

# Forecasting with Prophet
df_prophet = df_mensual[["FECHA", "cantidad_retiros"]].rename(
    columns={"FECHA": "ds", "cantidad_retiros": "y"}
)

m = Prophet(yearly_seasonality=True)
m.fit(df_prophet)

future = m.make_future_dataframe(periods=12, freq="ME")
forecast = m.predict(future)

max_hist_date = df_prophet["ds"].max()
forecast_hist = forecast[forecast["ds"] <= max_hist_date]
forecast_future = forecast[forecast["ds"] > max_hist_date]

# Visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Tablero de Retiros en Cajeros ATM - Author Kimberly Garcia", fontsize=16, color="purple")

# Custom colors
pink = "#ff69b4"
hotpink = "#ff1493"
purple = "#800080"
violet = "#ee82ee"

# Monthly Withdrawals Count (Line Chart)
axes[0, 0].plot(
    df_mensual["FECHA"],
    df_mensual["cantidad_retiros"],
    color=purple,
    linewidth=2
)
axes[0, 0].set_title("Cantidad de retiros por mes", color=purple)
axes[0, 0].tick_params(axis="x", rotation=45)

# Top 10 Terminals (Pink Bars)
axes[0, 1].bar(
    top10_terminales["TERMINAL"],
    top10_terminales["monto_total"],
    color=hotpink,
    edgecolor=purple
)
axes[0, 1].set_title("Top 10 Terminales por Monto Retirado", color=purple)
axes[0, 1].tick_params(axis="x", rotation=45)

#  Ticket Avergae ==========
axes[1, 0].plot(
    df_mensual["FECHA"],
    df_mensual["ticket_promedio"],
    color=violet,
    linewidth=2
)
axes[1, 0].set_title("Ticket promedio por mes", color=purple)
axes[1, 0].tick_params(axis="x", rotation=45)

# Prophet Forecast
axes[1, 1].plot(df_prophet["ds"], df_prophet["y"], label="Histórico", color=purple)
axes[1, 1].plot(forecast_hist["ds"], forecast_hist["yhat"], label="Modelo", color=violet)
axes[1, 1].plot(
    forecast_future["ds"],
    forecast_future["yhat"],
    linestyle="--",
    label="Pronóstico",
    color=hotpink,
    linewidth=2
)

axes[1, 1].set_title("Pronóstico 12 meses (Prophet)", color=purple)
axes[1, 1].legend()
axes[1, 1].tick_params(axis="x", rotation=45)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()


# ============================================
# Entrega: Realizarán la entrega de un documento resumen en el que indicarán:
#

summary_text = (
    "Indicadores mostrados en este tablero:\n\n"
    "1. Cantidad de retiros por mes:\n"
    "   Mide el número de transacciones de retiro aprobadas mensualmente.\n"
    "   Permite identificar y tendencias de demanda de dinero.\n\n"
    "2. Top 10 terminales por monto retirado:\n"
    "   Identifica los cajeros con mayor volumen de dinero retirado en el pais.\n"
    "   Sirve para priorizar recargas, mantenimiento y seguridad.\n\n"
    "3. Ticket promedio por mes:\n"
    "   Calcula el monto promedio retirado por transacción.\n"
    "   Ayuda a comprender el comportamiento de los clientes.\n\n"
    "4. Pronóstico de retiros (Prophet):\n"
    "   Proyección de la cantidad de retiros para los próximos 12 meses.\n"
    "   Útil para planificación operativa y decisiones financieras en los bancos de El Salvador."
)

plt.figtext(
    0.01, -0.08,            # Move upward so it's visible
    summary_text,
    fontsize=10,
    color="black",
    ha="left"
)


# Final layout + SINGLE show() call
plt.tight_layout(rect=[0, 0.12, 1, 0.95])
plt.show()
