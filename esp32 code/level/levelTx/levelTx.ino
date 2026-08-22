#define trigPin 5   // ESP32 -> sensor RX (Trig)
#define echoPin 18  // sensor TX (Echo) -> divider -> ESP32

long duration;
float distance;

void setup() {
  Serial.begin(115200);
  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);
  Serial.println("SR04M-2 pulse mode test");
}

void loop() {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(30); // some SR04M-2 clones want closer to 10-20us minimum, this should still work
  digitalWrite(trigPin, LOW);

  duration = pulseIn(echoPin, HIGH, 38000);
  if (duration == 0) {
    Serial.println("No echo received");
  } else {
    distance = duration * 0.0344 / 2;
    Serial.print("Distance: ");
    Serial.print(distance);
    Serial.println(" cm");
  }

  delay(100);
}