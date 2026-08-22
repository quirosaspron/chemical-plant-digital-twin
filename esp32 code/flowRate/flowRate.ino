const int flowPin = 4;          // Yellow wire
volatile long pulseCount = 0;   // Volatile allows the hardware to change the variable
unsigned long lastTime = 0;
float calibrationFactor = 595;  // Calibrate later based on experimental data (Count how many pulses to fill 1L)

void IRAM_ATTR pulseISR() {     // Using built in attribute that stores in Internal RAM to make it run faster
  pulseCount++;
}

void setup() {
  Serial.begin(115200);
  pinMode(flowPin, INPUT_PULLUP); // Reverses the logic to avoid noise
  attachInterrupt(digitalPinToInterrupt(flowPin), pulseISR, FALLING); // Changed rising to falling
  
  Serial.println("YF-B10-S Flow Sensor Ready");
}

void loop() {
  if (millis() - lastTime > 1000) {  // Every 1 second
    noInterrupts();                  // Safe read
    long pulses = pulseCount;
    pulseCount = 0;
    interrupts();
    
    float flowRate_LperMin = (pulses * 60.0) / calibrationFactor;  // Common formula variant
    float totalLiters = (pulses / calibrationFactor);              // Since last reset
    
    Serial.printf("Pulses: %ld | Flow: %.2f L/min | Total: %.1f L\n", 
                  pulses, flowRate_LperMin, totalLiters);
    
    lastTime = millis();
  }
}