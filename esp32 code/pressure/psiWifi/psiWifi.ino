#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include "../../secrets.h" // Copy esp32 code/secrets.h.example -> secrets.h

// ================= Pressure sensor (ADS1115) =================
Adafruit_ADS1115 ads;

// Voltage divider ratio = (R1+R2)/R2, i.e. how much the divider
// scales down the sensor's true output before it hits the ADS1115.
// EXAMPLE: if you used two equal resistors, ratio = 2.0.
// Measure your actual resistors and set this precisely.
const float DIVIDER_RATIO = 2.0;   // <-- set to your real divider ratio

// Sensor transfer function. Most ratiometric industrial pressure
// transducers (5V supply) output 0.5V at 0 psi(g) and 4.5V at full
// scale. Confirm against your sensor's datasheet.
const float V_AT_ZERO_PSI = 0.5;    // sensor output at 0 psi
const float V_AT_MAX_PSI  = 4.5;    // sensor output at rated full scale
const float PSI_MAX       = 100.0;  // <-- set to your sensor's rated max psi

// ================= Ultrasonic sensor (JSN-SR04T) =================
#define echoPin 27
#define trigPin 26
long duration;
float distance;

// ================= WiFi / MQTT =================
const char* ssid        = WIFI_SSID;
const char* password    = WIFI_PASSWORD;
const char* mqtt_server = MQTT_BROKER_IP;
const int   mqtt_port   = MQTT_BROKER_PORT;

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
    if (client.connect("ESP32_Pressure_Level_Node")) {
      Serial.println("connected");
    } else {
      Serial.print("failed, rc=");
      Serial.print(client.state());
      Serial.println(" try again in 5 seconds");
      delay(5000);
    }
  }
}

// Converts a raw ADS1115 reading (post-divider) into psi:
// 1. Undo the divider to recover the sensor's true output voltage.
// 2. Map that voltage linearly onto the sensor's rated psi range.
float voltageToPSI(float adcVoltage) {
  float sensorVoltage = adcVoltage * DIVIDER_RATIO;
  float psi = (sensorVoltage - V_AT_ZERO_PSI) *
              (PSI_MAX / (V_AT_MAX_PSI - V_AT_ZERO_PSI));
  return psi;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22); // ESP32 SDA, SCL

  if (!ads.begin()) {
    Serial.println("Failed to initialize ADS1115.");
    while (1);
  }
  ads.setGain(GAIN_ONE); // +/-4.096V range — confirm this stays above
                          // your post-divider max voltage with margin

  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);

  setup_wifi();
  client.setServer(mqtt_server, mqtt_port);

  Serial.println("Pressure + distance node starting...");
  delay(500);
}

void loop() {
  if (!client.connected()) {
    reconnect();
  }
  client.loop();

  // ---------- Ultrasonic distance ----------
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(30);
  digitalWrite(trigPin, LOW);

  duration = pulseIn(echoPin, HIGH, 38000);
  if (duration == 0) {
    Serial.println("No echo received — out of range or wiring issue");
  } else {
    distance = duration * 0.0344 / 2;
    Serial.print("Distance: ");
    Serial.print(distance);
    Serial.println(" cm");

    char distPayload[16];
    dtostrf(distance, 6, 2, distPayload); // safer than String() for floats
    client.publish("column4/level", distPayload);
  }

  // ---------- Pressure ----------
  int16_t adc0 = ads.readADC_SingleEnded(0);
  float adcVoltage = ads.computeVolts(adc0);
  float psi = voltageToPSI(adcVoltage);

  Serial.print("Pressure: ");
  Serial.print(psi);
  Serial.println(" psi");

  char psiPayload[16];
  dtostrf(psi, 6, 2, psiPayload);
  client.publish("column4/pressure", psiPayload);

  // Non-blocking wait so client.loop() stays alive
  unsigned long start = millis();
  while (millis() - start < 1000) {
    client.loop();
    delay(50);
  }
}