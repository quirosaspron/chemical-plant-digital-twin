import paho.mqtt.client as mqtt
import time
import sqlite3
import os

# --- CONFIGURACIÓN DE RED ---
MQTT_BROKER = "localhost"
MQTT_TOPIC = "#"  # Escucha todo lo que empiece con "column/"
DB_FILE = "planta_destilacion.db"

# --- CONFIGURACIÓN INICIAL DE LA BASE DE DATOS ---
# Conectamos a la base de datos (si no existe, SQLite la crea automáticamente)
conn = sqlite3.connect(DB_FILE)
cursor = conn.cursor()

# Creamos la tabla industrial para almacenar las series temporales de los sensores
cursor.execute('''
    CREATE TABLE IF NOT EXISTS lecturas_sensores (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        sensor_topic TEXT NOT NULL,
        valor REAL NOT NULL
    )
''')
conn.commit()
conn.close()
print(f" Base de datos '{DB_FILE}' inicializada correctamente.")


# --- FUNCIONES CALLBACK DE MQTT ---
def on_connect(client, userdata, flags, rc):
    print(f" Conectado al Broker Mosquitto con código de resultado: {rc}")
    client.subscribe(MQTT_TOPIC)


def on_message(client, userdata, msg):
    topic = msg.topic
    
    try:
        # Decodificamos el valor que manda el ESP32 a flotante
        payload = float(msg.payload.decode("utf-8"))
        timestamp_local = time.strftime('%Y-%m-%d %H:%M:%S')

        # --- INSERCIÓN EN LA BASE DE DATOS ---
        # Abrimos una conexión rápida para insertar el dato actual
        db_conn = sqlite3.connect(DB_FILE)
        db_cursor = db_conn.cursor()
        
        db_cursor.execute('''
            INSERT INTO lecturas_sensores (timestamp, sensor_topic, valor) 
            VALUES (?, ?, ?)
        ''', (timestamp_local, topic, payload))
        
        db_conn.commit()
        db_conn.close()

        print(f"[{timestamp_local}] Guardado -> {topic}: {payload} L/min")

    except ValueError:
        print(f" Error: No se pudo convertir el payload '{msg.payload}' a número.")


# --- EJECUCIÓN DEL CLIENTE DE RED ---
client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

client.connect(MQTT_BROKER, 1883, 60)
client.loop_forever()  # Se queda escuchando el Wi-Fi infinitamente