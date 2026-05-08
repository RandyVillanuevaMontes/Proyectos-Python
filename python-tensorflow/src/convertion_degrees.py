import tensorflow as tf
import numpy as np

# 1. Los datos (Entrada y Salida)
celsius    = np.array([-40, -10, 0, 8, 15, 22, 38, 45],  dtype=float)
fahrenheit = np.array([-40, 14, 32, 46, 59, 72, 100, 113],  dtype=float)

# 2. Definimos la CAPA
# 'units=1' significa que solo hay un nodo (una neurona)
# 'input_shape=[1]' porque solo entra un número a la vez (los grados Celsius)
capa = tf.keras.layers.Dense(units=1, input_shape=[1])

# 3. Creamos el modelo con esa capa
modelo = tf.keras.Sequential([capa])

# 4. Compilamos (le decimos cómo medir el error y cómo mejorar)
modelo.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)

# 5. ENTRENAMIENTO (Aquí es donde la capa "aprende")
# Le pedimos que recorra los datos 500 veces
modelo.fit(celsius, fahrenheit, epochs=500, verbose=False)

# 6. ¡PROBAMOS!
resultado = modelo.predict(np.array([100.0]))
print(f"El resultado para 100°C es {resultado[0][0]} Fahrenheit")