#include <WiFi.h>
#include <PubSubClient.h>
#include <Adafruit_MAX31865.h>
#include "../secrets.h" // Copy esp32 code/secrets.h.example -> secrets.h

// --- Configuración de Red e IP Local ---
const char* ssid        = WIFI_SSID;
const char* password    = WIFI_PASSWORD;
const char* mqtt_server = MQTT_BROKER_IP;
const int   mqtt_port   = MQTT_BROKER_PORT;

WiFiClient espClient;
PubSubClient client(espClient);

// --- Pines SPI de la Columna J (Lado Derecho) ---
#define CS_PIN   27  // Conecta a CS
#define SDI_PIN  25  // Conecta a SDI
#define SDO_PIN  26  // Conecta a SDO
#define CLK_PIN  32  // Conecta a CLK

Adafruit_MAX31865 thermo = Adafruit_MAX31865(CS_PIN, SDI_PIN, SDO_PIN, CLK_PIN);

// --- Constantes Físicas PT100 ---
#define RREF      430.0  // Resistencia de referencia en la placa
#define RNOMINAL  100.0  // 100 ohms a 0°C para PT100

// --- Control de Tiempo Asíncrono (Sin usar delay bloqueante) ---
unsigned long lastPublishTime = 0;
const unsigned long publishInterval = 15000; // Publicar estrictamente cada 15 segundos

void setup_wifi() {
  delay(10);
  Serial.print("\nConectando a ");
  Serial.println(ssid);
  WiFi.begin(ssid, password);
  
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWiFi Conectado con éxito.");
}

void reconnect() {
  while (!client.connected()) {
    Serial.print("Intentando conexión MQTT...");
    // ID único para este nodo para evitar colisiones en el Broker
    if (client.connect("ESP32_Temperatura_Node")) { 
      Serial.println("¡Conectado al Broker MQTT!");
    } else {
      Serial.print("Falló, rc=");
      Serial.print(client.state());
      Serial.println(" Reintentando en 5 segundos...");
      delay(5000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  setup_wifi();
  client.setServer(mqtt_server, mqtt_port);

  // Inicialización del hardware para 3 hilos industriales
  thermo.begin(MAX31865_3WIRE);
  Serial.println("Sistema MAX31865 + MQTT Inicializado de forma segura.");
}

void loop() {
  // Mantener la conexión MQTT viva
  if (!client.connected()) {
    reconnect();
  }
  client.loop();

  // Temporizador no bloqueante usando millis()
  unsigned long currentTime = millis();
  if (currentTime - lastPublishTime >= publishInterval) {
    lastPublishTime = currentTime;

    // 1. Leer temperatura mediante Callendar-Van Dusen
    float temp = thermo.temperature(RNOMINAL, RREF);
    uint8_t fault = thermo.readFault();

    if (fault) {
      Serial.print("Error detectado en el sensor: 0x");
      Serial.println(fault, HEX);
      thermo.clearFault();
      
      // Enviamos un código de falla estándar de la industria para alertar al backend
      client.publish("column4/temperature", "-999.00"); 
    } else {
      // 2. Imprimir en consola local para monitoreo en tiempo real
      Serial.print("Lectura Columna 4: ");
      Serial.print(temp);
      Serial.println(" °C");

      // 3. Convertir el float a cadena de caracteres (6 espacios totales, 2 decimales)
      char payload[16];
      dtostrf(temp, 6, 2, payload);

      // 4. Publicar el dato plano usando el esquema unificado de tópicos
      client.publish("column4/temperature", payload);
    }
  }
}