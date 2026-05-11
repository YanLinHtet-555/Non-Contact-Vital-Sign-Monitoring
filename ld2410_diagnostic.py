"""
LD2410 Radar Diagnostic Tool
Helps debug connection and data issues
"""

import serial
import serial.tools.list_ports
import time
import argparse

def list_ports():
    """List available serial ports."""
    ports = serial.tools.list_ports.comports()
    print("\n=== Available Serial Ports ===")
    for port in ports:
        print(f"  {port.device}: {port.description}")
    print()
    return [p.device for p in ports]

def test_raw_bytes(port, baud, duration=10):
    """Read and display raw bytes from serial port."""
    print(f"\n[TEST 1] Reading raw bytes from {port} at {baud} baud...")
    print(f"Duration: {duration} seconds\n")
    
    try:
        ser = serial.Serial(port, baud, timeout=1)
        time.sleep(0.5)
        ser.reset_input_buffer()
        
        start_time = time.time()
        total_bytes = 0
        frame_headers_found = 0
        
        print("Raw bytes (first 500 bytes):")
        print("-" * 60)
        
        all_bytes = bytearray()
        
        while time.time() - start_time < duration:
            if ser.in_waiting:
                data = ser.read(ser.in_waiting)
                all_bytes.extend(data)
                total_bytes += len(data)
                
                # Print first 500 bytes
                if len(all_bytes) <= 500:
                    hex_str = ' '.join(f'{b:02X}' for b in data)
                    print(hex_str)
            
            time.sleep(0.01)
        
        ser.close()
        
        print("-" * 60)
        print(f"\nTotal bytes received: {total_bytes}")
        print(f"Bytes per second: {total_bytes / duration:.1f}")
        
        # Analyze the data
        print("\n[ANALYSIS]")
        
        # Look for frame headers
        data_header = bytes([0xF4, 0xF3, 0xF2, 0xF1])
        cmd_header = bytes([0xFD, 0xFC, 0xFB, 0xFA])
        
        data_count = all_bytes.count(data_header[0])
        
        # Find complete headers
        idx = 0
        headers_found = []
        while idx < len(all_bytes) - 4:
            if all_bytes[idx:idx+4] == data_header:
                headers_found.append(('DATA', idx))
                idx += 4
            elif all_bytes[idx:idx+4] == cmd_header:
                headers_found.append(('CMD', idx))
                idx += 4
            else:
                idx += 1
        
        print(f"Data frame headers (F4 F3 F2 F1) found: {len([h for h in headers_found if h[0]=='DATA'])}")
        print(f"Command headers (FD FC FB FA) found: {len([h for h in headers_found if h[0]=='CMD'])}")
        
        if headers_found:
            print(f"\nFirst few headers at positions: {headers_found[:5]}")
            
            # Try to parse first frame
            for htype, pos in headers_found[:3]:
                if htype == 'DATA' and pos + 10 < len(all_bytes):
                    length = all_bytes[pos+4] | (all_bytes[pos+5] << 8)
                    data_type = all_bytes[pos+6]
                    head_byte = all_bytes[pos+7]
                    print(f"\nFrame at {pos}: length={length}, type=0x{data_type:02X}, head=0x{head_byte:02X}")
                    
                    if data_type == 0x01:
                        print("  → Engineering Mode frame")
                    elif data_type == 0x02:
                        print("  → Basic Mode frame")
        else:
            print("\n[WARNING] No valid frame headers found!")
            print("This could mean:")
            print("  1. Wrong baud rate")
            print("  2. Radar not connected properly")
            print("  3. ESP32 passthrough not working")
            
            # Check for any patterns
            if total_bytes > 0:
                print(f"\nFirst 50 bytes as hex:")
                print(' '.join(f'{b:02X}' for b in all_bytes[:50]))
                
                print(f"\nFirst 50 bytes as ASCII (printable only):")
                ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in all_bytes[:50])
                print(ascii_str)
        
        return total_bytes > 0
        
    except serial.SerialException as e:
        print(f"[ERROR] {e}")
        return False

def test_different_bauds(port):
    """Test different baud rates to find working one."""
    print(f"\n[TEST 2] Testing different baud rates on {port}...")
    
    baud_rates = [256000, 115200, 9600, 57600, 38400, 19200]
    
    for baud in baud_rates:
        print(f"\n--- Testing {baud} baud ---")
        try:
            ser = serial.Serial(port, baud, timeout=1)
            time.sleep(0.3)
            ser.reset_input_buffer()
            
            # Read for 2 seconds
            start = time.time()
            data = bytearray()
            while time.time() - start < 2:
                if ser.in_waiting:
                    data.extend(ser.read(ser.in_waiting))
                time.sleep(0.01)
            
            ser.close()
            
            if len(data) > 0:
                # Check for frame headers
                has_data_header = bytes([0xF4, 0xF3, 0xF2, 0xF1]) in data
                has_cmd_header = bytes([0xFD, 0xFC, 0xFB, 0xFA]) in data
                
                print(f"  Bytes received: {len(data)}")
                print(f"  Has data frames: {has_data_header}")
                print(f"  Sample: {' '.join(f'{b:02X}' for b in data[:20])}")
                
                if has_data_header:
                    print(f"  ✓ THIS BAUD RATE WORKS!")
                    return baud
            else:
                print(f"  No data received")
                
        except Exception as e:
            print(f"  Error: {e}")
    
    return None

def send_engineering_mode_commands(port, baud):
    """Send commands to enable engineering mode."""
    print(f"\n[TEST 3] Sending Engineering Mode commands...")
    
    CMD_ENABLE_CONFIG = bytes([0xFD, 0xFC, 0xFB, 0xFA, 
                               0x04, 0x00, 0xFF, 0x00, 0x01, 0x00,
                               0x04, 0x03, 0x02, 0x01])
    
    CMD_ENABLE_ENG = bytes([0xFD, 0xFC, 0xFB, 0xFA,
                            0x02, 0x00, 0x62, 0x00,
                            0x04, 0x03, 0x02, 0x01])
    
    CMD_END_CONFIG = bytes([0xFD, 0xFC, 0xFB, 0xFA,
                            0x02, 0x00, 0xFE, 0x00,
                            0x04, 0x03, 0x02, 0x01])
    
    try:
        ser = serial.Serial(port, baud, timeout=1)
        time.sleep(0.5)
        
        # Send enable config
        print("  Sending: Enable Config Mode")
        ser.write(CMD_ENABLE_CONFIG)
        time.sleep(0.2)
        resp = ser.read(ser.in_waiting) if ser.in_waiting else b''
        print(f"  Response: {resp.hex() if resp else 'none'}")
        
        # Send enable engineering
        print("  Sending: Enable Engineering Mode")
        ser.write(CMD_ENABLE_ENG)
        time.sleep(0.2)
        resp = ser.read(ser.in_waiting) if ser.in_waiting else b''
        print(f"  Response: {resp.hex() if resp else 'none'}")
        
        # Send end config
        print("  Sending: End Config Mode")
        ser.write(CMD_END_CONFIG)
        time.sleep(0.2)
        resp = ser.read(ser.in_waiting) if ser.in_waiting else b''
        print(f"  Response: {resp.hex() if resp else 'none'}")
        
        # Now read data frames
        print("\n  Reading data frames for 3 seconds...")
        time.sleep(0.5)
        ser.reset_input_buffer()
        
        start = time.time()
        data = bytearray()
        while time.time() - start < 3:
            if ser.in_waiting:
                data.extend(ser.read(ser.in_waiting))
            time.sleep(0.01)
        
        ser.close()
        
        print(f"  Received {len(data)} bytes")
        
        # Check data type
        if len(data) > 10:
            # Find a frame
            idx = data.find(bytes([0xF4, 0xF3, 0xF2, 0xF1]))
            if idx >= 0 and idx + 7 < len(data):
                data_type = data[idx + 6]
                print(f"  Data type byte: 0x{data_type:02X}")
                if data_type == 0x01:
                    print("  ✓ Engineering Mode is ACTIVE!")
                elif data_type == 0x02:
                    print("  ✗ Still in Basic Mode")
        
        return True
        
    except Exception as e:
        print(f"  Error: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="LD2410 Radar Diagnostic Tool")
    parser.add_argument("--port", "-p", type=str, help="Serial port")
    parser.add_argument("--baud", "-b", type=int, default=256000, help="Baud rate")
    parser.add_argument("--duration", "-d", type=int, default=10, help="Test duration")
    args = parser.parse_args()
    
    print("=" * 60)
    print("LD2410 RADAR DIAGNOSTIC TOOL")
    print("=" * 60)
    
    # List ports
    ports = list_ports()
    
    if not args.port:
        if ports:
            args.port = input("Enter port to test: ").strip()
        else:
            print("[ERROR] No ports available!")
            return
    
    # Test 1: Raw bytes
    print("\n" + "=" * 60)
    test_raw_bytes(args.port, args.baud, args.duration)
    
    # Test 2: Different baud rates
    print("\n" + "=" * 60)
    working_baud = test_different_bauds(args.port)
    
    if working_baud:
        # Test 3: Engineering mode
        print("\n" + "=" * 60)
        send_engineering_mode_commands(args.port, working_baud)
    
    print("\n" + "=" * 60)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 60)
    
    print("\nRECOMMENDATIONS:")
    if working_baud:
        print(f"  • Use baud rate: {working_baud}")
        print(f"  • Run: python ld2410_collector.py --port {args.port} --baud {working_baud}")
    else:
        print("  • Check wiring: Radar TX → ESP32 GPIO27, Radar RX → ESP32 GPIO26")
        print("  • Ensure ESP32 passthrough is uploaded")
        print("  • Try power cycling the radar")

if __name__ == "__main__":
    main()
