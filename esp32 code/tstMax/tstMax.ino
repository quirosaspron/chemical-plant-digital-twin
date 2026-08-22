#include <Adafruit_MAX31865.h>

// --- MAX31865 Hardware SPI Pins (Todos en tu columna J libre) ---
#define CS_PIN   27  // Conecta al pin CS del MAX
#define SDI_PIN  25  // Conecta al pin SDI del MAX
#define SDO_PIN  26  // Conecta al pin SDO del MAX
#define CLK_PIN  32  // Conecta al pin CLK del MAX

// Inicializamos el chip usando SPI por software en esos pines libres
Adafruit_MAX31865 thermo = Adafruit_MAX31865(CS_PIN, SDI_PIN, SDO_PIN, CLK_PIN);

// --- Constantes de Calibración ---
#define RREF      430.0  // Resistencia de referencia (el bloque "431" en tu placa)
#define RNOMINAL  100.0  // PT100 tiene 100 ohms a 0°C

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10); // Espera a que se abra el monitor serie

  Serial.println("\n=== DIAGNÓSTICO DEL SENSOR MAX31865 ===");
  
  // Inicializa el chip configurado estrictamente para tus 3 hilos soldados
  thermo.begin(MAX31865_3WIRE); 
  Serial.println("MAX31865 Inicializado. Leyendo datos...");
}

void loop() {
  // 1. Leer la temperatura usando la ecuación matemática interna (Callendar-Van Dusen)
  float temp = thermo.temperature(RNOMINAL, RREF);
  
  // 2. Leer si el chip tiene registros de error de hardware
  uint8_t fault = thermo.readFault();

  if (fault) {
    Serial.print("¡ALERTA DE ERROR! Código hexadecimal: 0x"); 
    Serial.println(fault, HEX);
    
    // Desglose de primeros principios para saber qué se rompió eléctricamente:
    if (fault & MAX31865_FAULT_HIGHTHRESH) Serial.println("   -> Umbral alto superado (Resistencia muy alta)");
    if (fault & MAX31865_FAULT_LOWTHRESH)  Serial.println("   -> Umbral bajo superado (Resistencia muy baja)");
    if (fault & MAX31865_FAULT_REFINLOW)   Serial.println("   -> Error en voltaje de referencia (REFIN- < 0.85 x BIAS)");
    if (fault & MAX31865_FAULT_REFINHIGH)  Serial.println("   -> ¡CORTOCIRCUITO detectado! (REFIN- > 0.85 x BIAS)");
    if (fault & MAX31865_FAULT_RTDINLOW)   Serial.println("   -> Pin RTDIN- en corto");
    if (fault & MAX31865_FAULT_OVUV)       Serial.println("   -> Problema de sobre/bajo voltaje");
    
    thermo.clearFault(); // Limpiar el registro para la siguiente lectura
  } else {
    // Si no hay errores, el chip está vivo y tu soldadura es un éxito
    Serial.print("✅ Chip Conectado. Temperatura: ");
    Serial.print(temp);
    Serial.println(" °C");
  }

  delay(1000); // Muestra datos cada segundo
}