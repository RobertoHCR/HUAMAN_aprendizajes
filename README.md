# Predicción del tipo de aprendizaje

El archivo tiene 150 registros, 50 de cada tipo de aprendizaje. Se usaron los puntajes de Clase magistral, Taller, Seminario y Entrenamiento para predecir la clase (auditivo, kinestésico o visual). El ID se conservó para ubicar cada registro en los archivos de resultados.

## Evaluación

Se dividieron los datos en cinco grupos. En cada ronda, los modelos se entrenaron con 120 registros y se probaron con los 30 restantes. Todos usaron la misma división (semilla 42). Los registros con los mismos cuatro puntajes quedaron juntos para que un perfil idéntico no apareciera en entrenamiento y prueba en una misma ronda. Para las redes, la regresión y K-NN, los puntajes se estandarizaron con los datos de entrenamiento de cada ronda.

## Redes neuronales

La primera red tuvo una capa oculta de 12 neuronas. La segunda tuvo dos capas ocultas de 12 neuronas cada una. En ambas se usó activación ReLU, optimizador L-BFGS, regularización L2 (`alpha=0.01`) y un máximo de 2 000 iteraciones.

Las dos redes dieron las mismas predicciones, incluso en los dos casos en que se equivocaron (ID 93 y 121). Con la segunda capa, el número de parámetros subió de 99 a 255 y la exactitud quedó en 98,67 %.

| Clase real / predicha | Auditivo | Kinestésico | Visual |
| --- | ---: | ---: | ---: |
| Auditivo | 49 | 0 | 1 |
| Kinestésico | 0 | 50 | 0 |
| Visual | 1 | 0 | 49 |

En la diagonal están los 148 aciertos. La red confundió un caso auditivo con visual y uno visual con auditivo.

## Regresión logística

Se usó una regresión logística multinomial con regularización L2 y `C=1`. Acertó 146 casos, dos menos que las redes. La diferencia fue de 1,33 puntos porcentuales.

## Ensamble

Se combinaron W-J48, K-NN y la red de dos capas. Para cada registro se promediaron las probabilidades de los tres modelos y se eligió la clase con el promedio más alto. El árbol J48 de Weka usó poda, confianza de 0,25 y un mínimo de dos instancias por hoja. K-NN usó cinco vecinos, distancia euclidiana y el mismo peso para cada vecino.

| Modelo | Aciertos de 150 | Exactitud | F1 macro |
| --- | ---: | ---: | ---: |
| Red inicial | 148 | 98,67 % | 98,67 % |
| Red de dos capas | 148 | 98,67 % | 98,67 % |
| Regresión logística | 146 | 97,33 % | 97,33 % |
| W-J48 | 139 | 92,67 % | 92,69 % |
| K-NN | 141 | 94,00 % | 93,97 % |
| Ensamble | 143 | 95,33 % | 95,33 % |

El ensamble acertó cuatro casos más que el árbol y dos más que K-NN. Frente a la red de dos capas perdió cinco aciertos. En esos cinco casos, el árbol y K-NN coincidieron en una clase equivocada. De los siete errores del ensamble, cinco fueron de la clase auditiva. En esta evaluación, la red de una sola capa obtuvo el mejor resultado con menos parámetros que la de dos capas.

## Cómo ejecutar el análisis

Con Python 3.12 y Java instalados, abre PowerShell en la carpeta del proyecto.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analisis.py
```

En macOS o Linux, crea el entorno con `python3 -m venv .venv` y usa `.venv/bin/python` en los otros dos comandos. La primera ejecución descarga Weka 3.8.6. Los dos archivos `.xls` se guardan en `resultados/`.

Para reconstruir el repositorio Git desde el archivo incluido, ejecuta `git clone Aprendizajes.bundle Aprendizajes`. Si necesitas probar el ID como entrada, añade `--incluir-id --salida resultados_con_id` al comando que ejecuta el análisis.
