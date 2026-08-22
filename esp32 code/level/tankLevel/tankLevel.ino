#include <WiFi.h>
#include <PubSubClient.h>
#define echoPin 27 // attach pin GPIO18 to pin Echo of JSN-SR04
#define trigPin 26  // attach pin GPIO5 ESP32 to pin Trig of JSN-SR04                     

// --- Network & MQTT Settings ---
// const char* ssid     = "Starlink";
// const char* password = "Diminombre04";
const char* ssid     = "INFINITUMB2AF";
const char* password = "CXfNUK9ekh";
const char* mqtt_server = "192.168.1.176"; // Your Computer's Local IP Address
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
  client.setServer(mqtt_server, 1883);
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
  client.publish("Tank1/tank_level", payload);

  // Non-blocking wait so client.loop() stays alive
  unsigned long start = millis();
  while (millis() - start < 1000) {
    client.loop();
    delay(50);
  }
  
}