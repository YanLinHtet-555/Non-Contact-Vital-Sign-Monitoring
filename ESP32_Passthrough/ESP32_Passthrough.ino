/*
 * ESP32 Serial Passthrough for LD2410 Radar
 * 
 * This bridges the LD2410 radar to your computer.
 * All processing is done in Python.
 * 
 * IMPORTANT: 
 *   - USB to Computer: 115200 baud (more reliable)
 *   - Radar connection: 256000 baud (LD2410 default)
 * 
 * Connections:
 *   LD2410 TX  -> ESP32 GPIO27 (RX)
 *   LD2410 RX  -> ESP32 GPIO26 (TX)
 *   LD2410 VCC -> 5V
 *   LD2410 GND -> GND
 * 
 * After uploading, run Python with: --baud 115200
 */

#define RADAR_RX 27  // ESP32 receives from radar
#define RADAR_TX 26  // ESP32 transmits to radar

HardwareSerial RadarSerial(1);

void setup() {
  // USB Serial to computer - use 115200 (reliable)
  Serial.begin(115200);
  
  // Radar Serial - must be 256000 (LD2410 default)
  RadarSerial.begin(256000, SERIAL_8N1, RADAR_RX, RADAR_TX);
  
  delay(100);
  Serial.println("ESP32 LD2410 Passthrough Ready");
  Serial.println("USB: 115200 | Radar: 256000");
}

void loop() {
  // Forward radar data to computer
  while (RadarSerial.available()) {
    Serial.write(RadarSerial.read());
  }
  
  // Forward computer commands to radar
  while (Serial.available()) {
    RadarSerial.write(Serial.read());
  }
}
