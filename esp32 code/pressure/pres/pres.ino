#include <Wire.h>
#include <Adafruit_ADS1X15.h>

Adafruit_ADS1115 ads; 

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22); // ESP32 SDA, SCL
  
  if (!ads.begin()) {
    Serial.println("Failed to initialize ADS1115.");
    while (1);
  }
  
  // GAIN_ONE allows measuring up to 4.096V.
  // Make sure your voltage divider keeps the signal under your 3.3V VDD.
  ads.setGain(GAIN_ONE); 
}

void loop() {
  int16_t adc0 = ads.readADC_SingleEnded(0);
  float voltage = ads.computeVolts(adc0);
  
  // Note: Multiply 'voltage' by your voltage divider ratio to get the actual sensor voltage.
  Serial.print("A0 Read Voltage: ");
  Serial.println(voltage);
  
  delay(500);
}