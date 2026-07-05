# Plan de Trabajo Implementado: Proyecto de Análisis Eléctrico Predictivo

## 1. Definición del Problema Predictivo

**Variable objetivo:** Potencia AC Generada (kW) por inversor / Potencia total de planta (kW)

**Enfoque triple:**
- **Diagnóstico no supervisado:** Clasificar los 24 inversores por salud operativa (eficiencia de conversión DC-AC)
- **Regresión supervisada:** Modelar la conversión DC→AC del Inversor 22 (identificado como saludable)
- **Forecasting:** Pronosticar la generación total de la planta a 24h vista usando rezagos temporales

**Justificación:** El dataset contiene 632,952 registros de 24 inversores solares. La eficiencia de conversión es un indicador clave de salud; predecir la producción permite optimizar la operación de la red.

---

## 2. Metodología y Selección Dinámica de Modelos

| Tipo | Algoritmo | Justificación (basada en EDA) |
|:---|:---|:---|
| No supervisado | K-Means (K=3) | Distribución multimodal de eficiencia; separación natural en 3 grupos de salud |
| Supervisado | Regresión Lineal, Random Forest, Gradient Boosting | Relación DC-AC altamente lineal (R² > 99.9%); se comparan 3 modelos |
| Forecasting | Persistencia (baseline), Regresión Lineal con lags, Gradient Boosting | Fuerte autocorrelación diaria (lag-24); se requiere modelo que capture estacionalidad |

---

## 3. Exploración y Preparación de Datos (Resumen)

- **Carga:** 632,952 filas, 119 variables, rango 2017-11 a 2023-11
- **Calidad:** 0 duplicados; ~183k nulos menores imputados (ffill/bfill)
- **Correcciones:** Inversor 15 renombrado (typo); Inversor 05 con voltaje DC imputado (promedio otros 23)
- **Ingeniería:** DC Power (kW) = I_dc × V_dc / 1000; Eficiencia (%) = P_ac / P_dc × 100
- **Filtrado:** 295,541 registros diurnos (dc_current > 0.5A) para diagnóstico

---

## 4. Entrenamiento y Evaluación

### Tabla comparativa - Regresión (Inversor 22)

| Modelo | Train R² | Test R² | Test MAE (kW) | Test RMSE (kW) | Test MAPE (%) |
|:---|---:|---:|---:|---:|---:|
| Regresión Lineal | 0.9971 | 0.9974 | 0.360 | 0.528 | 15.57 |
| Gradient Boosting | 0.9997 | 0.9997 | 0.088 | 0.168 | 1.55 |
| Random Forest | 0.9996 | 0.9996 | 0.121 | 0.215 | 2.20 |

### Tabla comparativa - Forecasting (Planta Total)

| Modelo | RMSE (kW) | MAE (kW) | MAPE (%) |
|:---|---:|---:|---:|
| Persistencia (Lag-24) | 134.3 | 52.1 | 177.8 |
| Regresión Lineal con Lags | 52.7 | 30.4 | 103.2 |
| Gradient Boosting | **36.0** | **15.2** | **54.6** |

### Diagnóstico No Supervisado
- K-Means con K=3 (Silueta: 0.34) clasificó los inversores en:
  - **Óptimo (Saludable):** Alta eficiencia (>97.9%), baja volatilidad
  - **Sub-óptimo:** Eficiencia moderada con pérdidas recurrentes
  - **Crítico:** Alta volatilidad o fallas de sensor

---

## 5. Interpretación de Resultados y Limitaciones

- **Regresión:** La relación DC-AC es casi perfectamente lineal. Gradient Boosting con ajuste de hiperparámetros (GridSearchCV) es el mejor modelo (R² = 0.9997). Validación cruzada 5-fold confirma estabilidad (CV R² > 0.999).
- **Forecasting:** Gradient Boosting reduce RMSE en 73% vs baseline. Los mejores hiperparámetros se encontraron mediante GridSearchCV con validación cruzada temporal.
- **Clustering:** La separación es clara pero K=3 es una simplificación; algunos inversores fronterizos podrían reclasificarse con más datos.
- **MAPE alto en regresión** se debe a valores bajos de potencia (amanecer/atardecer) donde el error porcentual se amplifica.

### Limitaciones del Estudio

1. **Generalización:** Los modelos fueron entrenados exclusivamente con datos de una planta solar (6 años de registro). No se garantiza el mismo rendimiento en plantas con distinta configuración geográfica, tecnológica o climática.

2. **Dependencia Meteorológica:** El dataset no incluye variables exógenas como irradiancia solar, temperatura ambiente o nubosidad. El forecasting depende únicamente de rezagos temporales de la propia serie, lo que limita la precisión en días con condiciones meteorológicas atípicas (tormentas, nubosidad variable).

3. **Estacionalidad Anual:** Aunque los rezagos lag_24 y lag_48 capturan el ciclo diario, no se modela explícitamente la estacionalidad anual (verano/invierno). Las predicciones a más de 7 días podrían degradarse sin features estacionales explícitos.

4. **Sensibilidad a Fallas de Sensor:** Los modelos asumen disponibilidad continua de todos los sensores. La imputación del voltaje DC del Inv05 (promedio de otros 23 inversores) introduce una incertidumbre no cuantificada: si múltiples sensores fallan simultáneamente, esta aproximación no es válida.

5. **MAPE como Métrica:** El MAPE puede ser engañosamente alto cuando la potencia real es baja (amanecer/atardecer), ya que pequeños errores absolutos generan porcentajes grandes. Se recomienda priorizar MAE y RMSE para decisiones operativas sobre el MAPE.

---

## 6. Conclusiones y Aportaciones Accionables

1. **Imputación sin sesgo:** El voltaje DC del Inversor 05 se recuperó usando el promedio de los otros 23 inversores, evitando descartar ~300k registros.
2. **Diagnóstico en tiempo real:** El pipeline K-Means puede ejecutarse diariamente para detectar degradación de inversores antes de una falla total.
3. **Sensor virtual:** El modelo de regresión (R² > 99.9%) puede reemplazar sensores físicos de potencia AC en caso de falla, funcionando como respaldo digital.
4. **Optimización de red:** El forecasting con Gradient Boosting permite a los operadores anticipar la generación con 24h de antelación, mejorando la programación de vertidos y almacenamiento.
5. **Reproducibilidad:** Todo el código está modularizado en `src/` y el notebook `notebooks/EVA02_analisis_completo.ipynb` se ejecuta secuencialmente sin errores.
