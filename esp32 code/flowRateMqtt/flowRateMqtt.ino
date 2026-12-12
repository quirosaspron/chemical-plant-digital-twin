#include <WiFi.h>
#include <PubSubClient.h>
#include "../secrets.h" // Copy esp32 code/secrets.h.example -> secrets.h

// --- Network & MQTT Settings ---
const char* ssid        = WIFI_SSID;
const char* password    = WIFI_PASSWORD;
const char* mqtt_server = MQTT_BROKER_IP;
const int   mqtt_port   = MQTT_BROKER_PORT;
const int flowPin = 4;          // Yellow wire
volatile long pulseCount = 0;   // Volatile allows the hardware to change the variable
unsigned long lastTime = 0;
float calibrationFactor = 595;  // Calibrate later based on experimental data (Count how many pulses to fill 1L)

WiFiClient espClient;
PubSubClient client(espClient);

void setup_wifi() {
  delay(10);
  Serial.print("\nConnecting to ");
  Serial.println(ssid);
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWiFi connected.");
}

void reconnect() {
  while (!client.connected()) {
    Serial.print("Attempting MQTT connection...");
    if (client.connect("ESP32_Flow_Node")) {
      Serial.println("connected");
    } else {
      Serial.print("failed, rc=");
      Serial.print(client.state());
      Serial.println(" try again in 5 seconds");
      delay(5000);
    }
  }
}

void IRAM_ATTR pulseISR() {     // Using built in attribute that stores in Internal RAM to make it run faster
  pulseCount++;
}

void setup() {
  Serial.begin(115200);
  setup_wifi();
  client.setServer(mqtt_server, mqtt_port);
  pinMode(flowPin, INPUT_PULLUP); // Reverses the logic to avoid noise
  attachInterrupt(digitalPinToInterrupt(flowPin), pulseISR, FALLING); // Changed rising to falling
  
  Serial.println("YF-B10-S Flow Sensor Ready");
}

void loop() {
  if (!client.connected()) {
    reconnect();
  }
  client.loop();
  if (millis() - lastTime > 1000) {  // Every 1 second
    noInterrupts();                  // Safe read
    long pulses = pulseCount;
    pulseCount = 0;
    interrupts();
    
    float flowRate_LperMin = (pulses * 60.0) / calibrationFactor;  // Common formula variant

    // Convert float data to a string payload
    char payload[10];
    dtostrf(flowRate_LperMin, 4, 2, payload);

    // Publish to MQTT Broker using unified Column 4 topic schema
    client.publish("column4/feed_flow", payload);
    
    Serial.printf("Published Flow: %s L/min\n", payload);
    lastTime = millis();
  }
}