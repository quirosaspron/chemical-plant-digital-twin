#include <WiFi.h>
#include <PubSubClient.h>
#include "../../secrets.h" // Copy esp32 code/secrets.h.example -> secrets.h
#define echoPin 27 // attach pin GPIO27 to pin Echo of JSN-SR04T
#define trigPin 26 // attach pin GPIO26 to pin Trig of JSN-SR04T

// --- Network & MQTT Settings ---
const char* ssid        = WIFI_SSID;
const char* password    = WIFI_PASSWORD;
const char* mqtt_server = MQTT_BROKER_IP;
const int   mqtt_port   = MQTT_BROKER_PORT;
long duration; // Time taken for the pulse to reach the receiver
float distance; 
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
  delay(500);
}

void reconnect() {
  while (!client.connected()) {
    Serial.print("Attempting MQTT connection...");
    if (client.connect("ESP32_Level_Node")) {
      Serial.println("connected");
    } else {
      Serial.print("failed, rc=");
      Serial.print(client.state());
      Serial.println(" try again in 5 seconds");
      delay(5000);
    }
  }
}


void setup() {
  Serial.begin(115200);
  setup_wifi();
  client.setServer(mqtt_server, mqtt_port);
  pinMode(trigPin, OUTPUT); 
  pinMode(echoPin, INPUT);  
  Serial.println("Distance measurement using JSN-SR04T");
  delay(500);
}

void loop() {
  if (!client.connected()) {
    reconnect();
  }
  client.loop();
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2); 

  digitalWrite(trigPin, HIGH); // turn on the Trigger to generate pulse
  delayMicroseconds(30);
  digitalWrite(trigPin, LOW); // Turn off the pulse trigger to stop pulse

  duration = pulseIn(echoPin, HIGH, 38000);
  if (duration == 0) {
    Serial.println("No echo received — out of range or wiring issue");
    return; // skip this reading
  }
  distance = duration * 0.0344 / 2; 

  Serial.print("Distance: ");
  Serial.print(distance);
  Serial.println(" cm");
 
  char payload[16];
  dtostrf(distance, 6, 2, payload);  // safer than String() for floats
  client.publish("column4/level", payload);

  // Non-blocking wait so client.loop() stays alive
  unsigned long start = millis();
  while (millis() - start < 1000) {
    client.loop();
    delay(50);
  }
  
}