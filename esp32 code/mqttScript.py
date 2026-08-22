import paho.mqtt.client as mqtt
import time

MQTT_BROKER = "localhost"
MQTT_TOPIC = "column/#" # The '#' wildcard means "listen to all sub-topics under column"

def on_connect(client, userdata, flags, rc):
    print(f"Connected to Mosquitto Broker with result code {rc}")
    client.subscribe(MQTT_TOPIC)

def on_message(client, userdata, msg):
    topic = msg.topic
    payload = float(msg.payload.decode("utf-8"))
    timestamp = time.time()
    
    print(f"[{timestamp}] Topic: {topic} | Value: {payload} L/min")
    
    # --- NEXT STEP: DATABASE INSERTION ---
    # Here you will write an INSERT query to send this data into your database.
    # example: cursor.execute("INSERT INTO sensor_data (time, topic, value) VALUES (%s, %s, %s)", (timestamp, topic, payload))

client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

client.connect(MQTT_BROKER, 1883, 60)
client.loop_forever() # Non-blocking loop waiting for Wi-Fi data