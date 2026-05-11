"""
================================================================================
LD2410 Radar Data Collector - Python Only Version
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring
Institution: Asian Institute of Technology
Date: January 2025

Description:
This script directly communicates with the LD2410 radar sensor via serial port.
No Arduino code needed - just connect radar to USB-to-Serial adapter or use
ESP32 as a simple passthrough.

Hardware Options:
    Option A: USB-to-Serial Adapter (CP2102/CH340) directly to LD2410
    Option B: ESP32 running simple passthrough sketch

Usage:
    python ld2410_collector.py --port COM3 --duration 180 --distance 0.5
    python ld2410_collector.py --port COM3 --duration 180 --realtime  # With live plot

================================================================================
"""

import serial
import serial.tools.list_ports
import json
import os
import time
import argparse
import struct
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, asdict
from collections import deque
import threading

# Try to import plotting libraries (optional)
try:
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class RadarReading:
    """Single radar reading data structure."""
    timestamp_ms: int = 0
    target_state: int = 0           # 0=None, 1=Moving, 2=Stationary, 3=Both
    moving_distance_cm: int = 0
    moving_energy: int = 0          # 0-100
    stationary_distance_cm: int = 0
    stationary_energy: int = 0      # 0-100
    detection_distance_cm: int = 0
    moving_energy_gates: List[int] = None      # 9 gates
    stationary_energy_gates: List[int] = None  # 9 gates
    is_engineering_mode: bool = False
    
    def __post_init__(self):
        if self.moving_energy_gates is None:
            self.moving_energy_gates = [0] * 9
        if self.stationary_energy_gates is None:
            self.stationary_energy_gates = [0] * 9
    
    def to_compact_dict(self) -> Dict:
        """Convert to compact dictionary for JSON storage."""
        return {
            "t": self.timestamp_ms,
            "s": self.target_state,
            "md": self.moving_distance_cm,
            "me": self.moving_energy,
            "sd": self.stationary_distance_cm,
            "se": self.stationary_energy,
            "dd": self.detection_distance_cm,
            "mg": self.moving_energy_gates,
            "sg": self.stationary_energy_gates,
            "eng": self.is_engineering_mode
        }


# ============================================================================
# LD2410 PROTOCOL CONSTANTS
# ============================================================================

class LD2410Protocol:
    """LD2410 radar protocol constants and frame builders."""
    
    # Data frame markers
    FRAME_HEADER = bytes([0xF4, 0xF3, 0xF2, 0xF1])
    FRAME_END = bytes([0xF8, 0xF7, 0xF6, 0xF5])
    
    # Command frame markers
    CMD_HEADER = bytes([0xFD, 0xFC, 0xFB, 0xFA])
    CMD_END = bytes([0x04, 0x03, 0x02, 0x01])
    
    # Data types
    DATA_TYPE_ENGINEERING = 0x01
    DATA_TYPE_BASIC = 0x02
    
    # Target states
    TARGET_NONE = 0x00
    TARGET_MOVING = 0x01
    TARGET_STATIONARY = 0x02
    TARGET_BOTH = 0x03
    
    # Commands
    CMD_ENABLE_CONFIG = bytes([0xFD, 0xFC, 0xFB, 0xFA, 
                               0x04, 0x00,           # Length: 4
                               0xFF, 0x00,           # Command: Enable config
                               0x01, 0x00,           # Value
                               0x04, 0x03, 0x02, 0x01])
    
    CMD_END_CONFIG = bytes([0xFD, 0xFC, 0xFB, 0xFA,
                            0x02, 0x00,              # Length: 2
                            0xFE, 0x00,              # Command: End config
                            0x04, 0x03, 0x02, 0x01])
    
    CMD_ENABLE_ENGINEERING = bytes([0xFD, 0xFC, 0xFB, 0xFA,
                                    0x02, 0x00,      # Length: 2
                                    0x62, 0x00,      # Command: Enable engineering
                                    0x04, 0x03, 0x02, 0x01])
    
    CMD_DISABLE_ENGINEERING = bytes([0xFD, 0xFC, 0xFB, 0xFA,
                                     0x02, 0x00,     # Length: 2
                                     0x63, 0x00,     # Command: Disable engineering
                                     0x04, 0x03, 0x02, 0x01])
    
    CMD_READ_VERSION = bytes([0xFD, 0xFC, 0xFB, 0xFA,
                              0x02, 0x00,            # Length: 2
                              0xA0, 0x00,            # Command: Read version
                              0x04, 0x03, 0x02, 0x01])
    
    CMD_RESTART = bytes([0xFD, 0xFC, 0xFB, 0xFA,
                         0x02, 0x00,                 # Length: 2
                         0xA3, 0x00,                 # Command: Restart
                         0x04, 0x03, 0x02, 0x01])


# ============================================================================
# LD2410 RADAR CLASS
# ============================================================================

class LD2410Radar:
    """
    Class for communicating with LD2410 radar sensor.
    
    Handles:
    - Serial connection
    - Sending configuration commands
    - Parsing radar data frames
    - Extracting energy values for vital sign monitoring
    """
    
    def __init__(self, port: str, baud_rate: int = 256000):
        """
        Initialize LD2410 radar connection.
        
        Args:
            port: Serial port (e.g., 'COM3' or '/dev/ttyUSB0')
            baud_rate: Baud rate (default 256000 for LD2410)
        """
        self.port = port
        self.baud_rate = baud_rate
        self.serial_conn: Optional[serial.Serial] = None
        self.is_connected = False
        self.engineering_mode = False
        
        # Buffer for frame parsing
        self.buffer = bytearray()
        self.max_buffer_size = 1024
        
        # Latest reading
        self.current_reading = RadarReading()
        self.reading_valid = False
        
    def connect(self) -> bool:
        """
        Connect to the radar sensor.
        
        Returns:
            bool: True if connected successfully
        """
        try:
            print(f"[INFO] Connecting to LD2410 on {self.port} at {self.baud_rate} baud...")
            
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.1,
                write_timeout=1
            )
            
            time.sleep(0.5)  # Wait for connection to stabilize
            self.serial_conn.reset_input_buffer()
            self.serial_conn.reset_output_buffer()
            
            self.is_connected = True
            print(f"[OK] Connected to {self.port}")
            return True
            
        except serial.SerialException as e:
            print(f"[ERROR] Failed to connect: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from the radar sensor."""
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            self.is_connected = False
            print("[INFO] Disconnected from radar")
    
    def _send_command(self, command: bytes, wait_response: bool = True) -> bool:
        """
        Send a command to the radar.
        
        Args:
            command: Command bytes to send
            wait_response: Whether to wait for response
            
        Returns:
            bool: True if command sent successfully
        """
        if not self.is_connected:
            return False
        
        try:
            self.serial_conn.write(command)
            self.serial_conn.flush()
            
            if wait_response:
                time.sleep(0.1)
                # Clear response
                while self.serial_conn.in_waiting:
                    self.serial_conn.read(self.serial_conn.in_waiting)
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to send command: {e}")
            return False
    
    def enable_engineering_mode(self) -> bool:
        """
        Enable engineering mode to get energy values for each gate.
        
        Engineering mode provides detailed energy readings for 9 distance gates,
        which are essential for vital sign detection.
        
        Returns:
            bool: True if engineering mode enabled successfully
        """
        print("[INFO] Enabling Engineering Mode...")
        
        # Step 1: Enter configuration mode
        if not self._send_command(LD2410Protocol.CMD_ENABLE_CONFIG):
            print("[ERROR] Failed to enable config mode")
            return False
        
        # Step 2: Enable engineering mode
        if not self._send_command(LD2410Protocol.CMD_ENABLE_ENGINEERING):
            print("[ERROR] Failed to enable engineering mode")
            return False
        
        # Step 3: Exit configuration mode
        if not self._send_command(LD2410Protocol.CMD_END_CONFIG):
            print("[ERROR] Failed to end config mode")
            return False
        
        self.engineering_mode = True
        print("[OK] Engineering Mode enabled")
        return True
    
    def disable_engineering_mode(self) -> bool:
        """Disable engineering mode."""
        print("[INFO] Disabling Engineering Mode...")
        
        self._send_command(LD2410Protocol.CMD_ENABLE_CONFIG)
        self._send_command(LD2410Protocol.CMD_DISABLE_ENGINEERING)
        self._send_command(LD2410Protocol.CMD_END_CONFIG)
        
        self.engineering_mode = False
        print("[OK] Engineering Mode disabled")
        return True
    
    def read_data(self) -> Optional[RadarReading]:
        """
        Read and parse radar data.
        
        Returns:
            RadarReading if valid data received, None otherwise
        """
        if not self.is_connected:
            return None
        
        # Read available data
        try:
            if self.serial_conn.in_waiting:
                new_data = self.serial_conn.read(self.serial_conn.in_waiting)
                self.buffer.extend(new_data)
        except Exception as e:
            return None
        
        # Prevent buffer overflow
        if len(self.buffer) > self.max_buffer_size:
            self.buffer = self.buffer[-self.max_buffer_size:]
        
        # Try to find and parse a complete frame
        reading = self._parse_buffer()
        if reading:
            self.current_reading = reading
            self.reading_valid = True
            return reading
        
        return None
    
    def _parse_buffer(self) -> Optional[RadarReading]:
        """
        Parse the buffer to find and decode a complete data frame.
        
        Frame structure:
        - Header: F4 F3 F2 F1
        - Length: 2 bytes (little endian)
        - Data type: 1 byte
        - Data: variable
        - End: F8 F7 F6 F5
        
        Returns:
            RadarReading if a valid frame was found and parsed
        """
        header = LD2410Protocol.FRAME_HEADER
        end = LD2410Protocol.FRAME_END
        
        # Find frame header
        header_pos = self.buffer.find(header)
        if header_pos == -1:
            # No header found, keep last few bytes in case header is split
            if len(self.buffer) > 4:
                self.buffer = self.buffer[-4:]
            return None
        
        # Remove data before header
        if header_pos > 0:
            self.buffer = self.buffer[header_pos:]
        
        # Check if we have enough data for length field
        if len(self.buffer) < 6:
            return None
        
        # Get data length (bytes 4-5, little endian)
        data_length = self.buffer[4] | (self.buffer[5] << 8)
        
        # Calculate total frame length
        # Header (4) + Length (2) + Data (data_length) + End (4)
        total_length = 4 + 2 + data_length + 4
        
        # Check if we have complete frame
        if len(self.buffer) < total_length:
            return None
        
        # Verify frame end
        frame_end_pos = 4 + 2 + data_length
        if self.buffer[frame_end_pos:frame_end_pos+4] != end:
            # Invalid frame, skip this header and try again
            self.buffer = self.buffer[4:]
            return None
        
        # Extract frame data
        frame = bytes(self.buffer[:total_length])
        
        # Remove frame from buffer
        self.buffer = self.buffer[total_length:]
        
        # Parse the frame
        return self._parse_frame(frame)
    
    def _parse_frame(self, frame: bytes) -> Optional[RadarReading]:
        """
        Parse a complete radar data frame.
        
        Args:
            frame: Complete frame bytes
            
        Returns:
            RadarReading with parsed data
        """
        if len(frame) < 10:
            return None
        
        # Get data type (byte 6)
        data_type = frame[6]
        
        # Check for head marker (0xAA)
        if frame[7] != 0xAA:
            return None
        
        reading = RadarReading()
        
        if data_type == LD2410Protocol.DATA_TYPE_ENGINEERING:
            return self._parse_engineering_frame(frame)
        elif data_type == LD2410Protocol.DATA_TYPE_BASIC:
            return self._parse_basic_frame(frame)
        
        return None
    
    def _parse_engineering_frame(self, frame: bytes) -> Optional[RadarReading]:
        """
        Parse engineering mode frame.
        
        Engineering frame structure (after header):
        - Byte 6: Data type (0x01)
        - Byte 7: Head (0xAA)
        - Byte 8: Target state
        - Bytes 9-10: Moving distance (cm)
        - Byte 11: Moving energy
        - Bytes 12-13: Stationary distance (cm)
        - Byte 14: Stationary energy
        - Bytes 15-16: Detection distance (cm)
        - Bytes 17-25: Moving energy gates (9 bytes)
        - Bytes 26-34: Stationary energy gates (9 bytes)
        """
        if len(frame) < 40:
            return None
        
        reading = RadarReading()
        reading.is_engineering_mode = True
        
        # Target state
        reading.target_state = frame[8]
        
        # Moving target
        reading.moving_distance_cm = frame[9] | (frame[10] << 8)
        reading.moving_energy = frame[11]
        
        # Stationary target
        reading.stationary_distance_cm = frame[12] | (frame[13] << 8)
        reading.stationary_energy = frame[14]
        
        # Detection distance
        reading.detection_distance_cm = frame[15] | (frame[16] << 8)
        
        # Moving energy gates (9 gates)
        reading.moving_energy_gates = list(frame[17:26])
        
        # Stationary energy gates (9 gates)
        reading.stationary_energy_gates = list(frame[26:35])
        
        return reading
    
    def _parse_basic_frame(self, frame: bytes) -> Optional[RadarReading]:
        """
        Parse basic mode frame.
        
        Basic frame structure (after header):
        - Byte 6: Data type (0x02)
        - Byte 7: Head (0xAA)
        - Byte 8: Target state
        - Bytes 9-10: Moving distance (cm)
        - Byte 11: Moving energy
        - Bytes 12-13: Stationary distance (cm)
        - Byte 14: Stationary energy
        - Bytes 15-16: Detection distance (cm)
        """
        if len(frame) < 20:
            return None
        
        reading = RadarReading()
        reading.is_engineering_mode = False
        
        # Target state
        reading.target_state = frame[8]
        
        # Moving target
        reading.moving_distance_cm = frame[9] | (frame[10] << 8)
        reading.moving_energy = frame[11]
        
        # Stationary target
        reading.stationary_distance_cm = frame[12] | (frame[13] << 8)
        reading.stationary_energy = frame[14]
        
        # Detection distance
        reading.detection_distance_cm = frame[15] | (frame[16] << 8)
        
        # No gate data in basic mode
        reading.moving_energy_gates = [0] * 9
        reading.stationary_energy_gates = [0] * 9
        
        return reading
    
    def test_connection(self, timeout: float = 3.0) -> bool:
        """
        Test if radar is responding with valid data.
        
        Args:
            timeout: How long to wait for data
            
        Returns:
            bool: True if valid data received
        """
        print("[INFO] Testing radar connection...")
        
        start_time = time.time()
        while time.time() - start_time < timeout:
            reading = self.read_data()
            if reading:
                print("[OK] Radar connection successful!")
                print(f"     Target State: {self._target_state_name(reading.target_state)}")
                print(f"     Engineering Mode: {'YES' if reading.is_engineering_mode else 'NO'}")
                print(f"     Stationary Distance: {reading.stationary_distance_cm} cm")
                print(f"     Stationary Energy: {reading.stationary_energy}")
                if reading.is_engineering_mode:
                    print(f"     Gate Energies: {reading.stationary_energy_gates}")
                return True
            time.sleep(0.01)
        
        print("[ERROR] No radar data received!")
        print("        Check connections:")
        print("        - Radar TX -> USB-Serial RX (or ESP32 GPIO27)")
        print("        - Radar RX -> USB-Serial TX (or ESP32 GPIO26)")
        print("        - Radar VCC -> 5V")
        print("        - Radar GND -> GND")
        return False
    
    @staticmethod
    def _target_state_name(state: int) -> str:
        """Convert target state number to name."""
        names = {
            0: "No target",
            1: "Moving target",
            2: "Stationary target",
            3: "Moving & Stationary"
        }
        return names.get(state, f"Unknown ({state})")


# ============================================================================
# DATA COLLECTOR CLASS
# ============================================================================

class RealTimePlotter:
    """Real-time plotter for live visualization during data collection."""
    
    def __init__(self, window_seconds: float = 30, sample_rate: float = 10):
        if not PLOTTING_AVAILABLE:
            raise ImportError("matplotlib and numpy required for real-time plotting")
        
        self.window_seconds = window_seconds
        self.sample_rate = sample_rate
        self.max_samples = int(window_seconds * sample_rate)
        
        # Data buffers
        self.timestamps = []
        self.energy_data = []
        self.gate_data = [[] for _ in range(9)]
        
        # Setup figure
        plt.ion()  # Interactive mode
        self.fig, self.axes = plt.subplots(2, 1, figsize=(12, 7))
        self.fig.suptitle('Real-Time LD2410 Radar Data', fontsize=12)
        
        # Main energy plot
        self.line_energy, = self.axes[0].plot([], [], 'b-', linewidth=1, label='Stationary Energy')
        self.axes[0].set_ylabel('Energy (0-100)')
        self.axes[0].set_title('Overall Stationary Energy')
        self.axes[0].set_ylim(0, 100)
        self.axes[0].legend(loc='upper right')
        self.axes[0].grid(True, alpha=0.3)
        
        # Gate energies plot
        self.gate_lines = []
        colors = plt.cm.viridis(np.linspace(0, 1, 9))
        for i in range(9):
            line, = self.axes[1].plot([], [], '-', color=colors[i], 
                                      linewidth=0.8, alpha=0.7, label=f'G{i}')
            self.gate_lines.append(line)
        
        self.axes[1].set_ylabel('Energy')
        self.axes[1].set_xlabel('Time (seconds)')
        self.axes[1].set_title('Per-Gate Energy (G0-G8)')
        self.axes[1].set_ylim(0, 100)
        self.axes[1].legend(loc='upper right', ncol=5, fontsize=8)
        self.axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def update(self, timestamp: float, energy: float, gate_energies: List[int]):
        """Update plot with new data."""
        self.timestamps.append(timestamp)
        self.energy_data.append(energy)
        
        for i, ge in enumerate(gate_energies[:9]):
            self.gate_data[i].append(ge)
        
        # Trim to window
        if len(self.timestamps) > self.max_samples:
            self.timestamps = self.timestamps[-self.max_samples:]
            self.energy_data = self.energy_data[-self.max_samples:]
            for i in range(9):
                self.gate_data[i] = self.gate_data[i][-self.max_samples:]
        
        # Update main energy line
        self.line_energy.set_data(self.timestamps, self.energy_data)
        
        # Update gate lines
        for i in range(9):
            if len(self.gate_data[i]) > 0:
                self.gate_lines[i].set_data(self.timestamps, self.gate_data[i])
        
        # Update x-axis limits
        if self.timestamps:
            t_max = self.timestamps[-1]
            t_min = max(0, t_max - self.window_seconds)
            self.axes[0].set_xlim(t_min, t_max + 1)
            self.axes[1].set_xlim(t_min, t_max + 1)
        
        # Redraw
        try:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
        except:
            pass
    
    def close(self):
        """Close the plot window."""
        plt.ioff()
        plt.close(self.fig)


class LD2410DataCollector:
    """
    High-level data collector for LD2410 radar.
    
    Handles:
    - Session management
    - Timed data collection
    - JSON file saving
    """
    
    def __init__(self, port: str, baud_rate: int = 256000, 
                 save_path: str = r"D:\Thesis\LD2410\data"):
        """
        Initialize the data collector.
        
        Args:
            port: Serial port
            baud_rate: Baud rate (256000 for direct connection, 115200 for ESP32 passthrough)
            save_path: Directory to save JSON files
        """
        self.radar = LD2410Radar(port, baud_rate)
        self.save_path = Path(save_path)
        self.samples: List[Dict] = []
        self.session_info: Dict = {}
        
        # Create save directory
        self.save_path.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Data will be saved to: {self.save_path}")
    
    def connect(self) -> bool:
        """Connect to radar."""
        return self.radar.connect()
    
    def disconnect(self):
        """Disconnect from radar."""
        self.radar.disconnect()
    
    def setup_radar(self) -> bool:
        """
        Setup radar for data collection.
        
        Enables engineering mode for detailed energy readings.
        """
        # Test connection first
        if not self.radar.test_connection():
            return False
        
        # Enable engineering mode
        if not self.radar.enable_engineering_mode():
            print("[WARNING] Could not enable engineering mode, continuing anyway...")
        
        # Verify engineering mode is working
        time.sleep(0.5)
        print("[INFO] Verifying engineering mode...")
        
        start_time = time.time()
        while time.time() - start_time < 3.0:
            reading = self.radar.read_data()
            if reading and reading.is_engineering_mode:
                print("[OK] Engineering mode verified")
                return True
            time.sleep(0.01)
        
        print("[WARNING] Engineering mode not confirmed, data may be limited")
        return True
    
    def collect_data(self, duration_seconds: int, sample_rate_hz: int = 10,
                    metadata: Optional[Dict] = None, realtime_plot: bool = False) -> Dict:
        """
        Collect radar data for specified duration.
        
        Args:
            duration_seconds: Collection duration
            sample_rate_hz: Target sample rate
            metadata: Session metadata (distance, posture, etc.)
            realtime_plot: Show real-time plot during collection
            
        Returns:
            Dict with session_info and samples
        """
        # Reset samples
        self.samples = []
        
        # Calculate sample interval
        sample_interval = 1.0 / sample_rate_hz
        
        # Create session info
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_info = {
            "session_id": session_id,
            "start_time": datetime.now().isoformat(),
            "duration_seconds": duration_seconds,
            "target_sample_rate_hz": sample_rate_hz,
            "radar_model": "HLK-LD2410",
            "frequency_ghz": 24,
            "serial_port": self.radar.port,
            "baud_rate": self.radar.baud_rate
        }
        
        # Add custom metadata
        if metadata:
            self.session_info.update(metadata)
        
        # Print session info
        print("\n" + "=" * 60)
        print("DATA COLLECTION SESSION")
        print("=" * 60)
        print(f"Session ID: {session_id}")
        print(f"Duration: {duration_seconds} seconds")
        print(f"Sample Rate: {sample_rate_hz} Hz")
        print(f"Real-time Plot: {'YES' if realtime_plot else 'NO'}")
        if metadata:
            print(f"Distance: {metadata.get('distance_m', 'N/A')} m")
            print(f"Posture: {metadata.get('posture', 'N/A')}")
            print(f"Environment: {metadata.get('environment', 'N/A')}")
            print(f"Light: {metadata.get('light_condition', 'N/A')}")
        print("=" * 60)
        print("\n[COLLECTING] Press Ctrl+C to stop early\n")
        
        # Initialize real-time plotter if requested
        plotter = None
        if realtime_plot:
            if PLOTTING_AVAILABLE:
                try:
                    plotter = RealTimePlotter(window_seconds=30, sample_rate=sample_rate_hz)
                    print("[INFO] Real-time plotting enabled")
                except Exception as e:
                    print(f"[WARNING] Could not initialize plotter: {e}")
                    plotter = None
            else:
                print("[WARNING] matplotlib not installed, skipping real-time plot")
        
        # Collection loop
        start_time = time.time()
        last_sample_time = start_time
        last_progress_time = start_time
        sample_count = 0
        error_count = 0
        
        try:
            while time.time() - start_time < duration_seconds:
                current_time = time.time()
                
                # Read radar data continuously
                reading = self.radar.read_data()
                
                # Sample at specified rate
                if current_time - last_sample_time >= sample_interval:
                    last_sample_time = current_time
                    
                    if reading or self.radar.reading_valid:
                        # Use latest valid reading
                        r = reading if reading else self.radar.current_reading
                        r.timestamp_ms = int((current_time - start_time) * 1000)
                        
                        sample_dict = r.to_compact_dict()
                        self.samples.append(sample_dict)
                        sample_count += 1
                        
                        # Update real-time plot
                        if plotter:
                            try:
                                plotter.update(
                                    current_time - start_time,
                                    r.stationary_energy,
                                    r.stationary_energy_gates
                                )
                            except Exception as e:
                                pass
                    else:
                        error_count += 1
                
                # Print progress every 10 seconds
                if current_time - last_progress_time >= 10:
                    elapsed = current_time - start_time
                    remaining = duration_seconds - elapsed
                    print(f"[PROGRESS] {elapsed:.0f}s elapsed | {remaining:.0f}s remaining | "
                          f"{sample_count} samples | {error_count} errors")
                    last_progress_time = current_time
                
                # Small delay to prevent CPU overload
                time.sleep(0.001)
                
        except KeyboardInterrupt:
            print("\n[INFO] Collection interrupted by user")
        
        finally:
            # Close plotter
            if plotter:
                try:
                    plotter.close()
                except:
                    pass
        
        # Update session info
        actual_duration = time.time() - start_time
        self.session_info["end_time"] = datetime.now().isoformat()
        self.session_info["actual_duration_seconds"] = round(actual_duration, 2)
        self.session_info["total_samples"] = len(self.samples)
        self.session_info["error_count"] = error_count
        
        if self.samples:
            self.session_info["actual_sample_rate_hz"] = round(len(self.samples) / actual_duration, 2)
        
        # Print summary
        print("\n" + "=" * 60)
        print("COLLECTION COMPLETE")
        print("=" * 60)
        print(f"Total Samples: {len(self.samples)}")
        print(f"Duration: {actual_duration:.1f} seconds")
        print(f"Actual Sample Rate: {self.session_info.get('actual_sample_rate_hz', 0):.1f} Hz")
        print(f"Errors: {error_count}")
        print("=" * 60 + "\n")
        
        return {
            "session_info": self.session_info,
            "samples": self.samples
        }
    
    def save_data(self, data: Optional[Dict] = None, filename: Optional[str] = None) -> Optional[str]:
        """
        Save collected data to JSON file.
        
        Args:
            data: Data to save (uses collected data if None)
            filename: Custom filename (auto-generated if None)
            
        Returns:
            Path to saved file, or None if failed
        """
        if data is None:
            data = {
                "session_info": self.session_info,
                "samples": self.samples
            }
        
        if not data.get("samples"):
            print("[WARNING] No samples to save!")
            return None
        
        # Generate filename
        if filename is None:
            filename = f"{data['session_info']['session_id']}.json"
        
        filepath = self.save_path / filename
        
        # Save to file
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            
            file_size = filepath.stat().st_size / 1024
            print(f"[OK] Data saved to: {filepath}")
            print(f"     File size: {file_size:.1f} KB")
            print(f"     Samples: {len(data['samples'])}")
            return str(filepath)
            
        except Exception as e:
            print(f"[ERROR] Failed to save data: {e}")
            return None


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def list_serial_ports():
    """List all available serial ports."""
    ports = serial.tools.list_ports.comports()
    print("\n=== Available Serial Ports ===")
    if not ports:
        print("No serial ports found!")
    else:
        for port in ports:
            print(f"  {port.device}: {port.description}")
    print("==============================\n")
    return [p.device for p in ports]


def get_experiment_metadata() -> Dict:
    """Interactive function to get experiment metadata."""
    print("\n=== EXPERIMENT SETUP ===\n")
    
    metadata = {}
    
    # Distance
    while True:
        try:
            distance = input("Enter radar-to-subject distance (meters) [0.5]: ").strip()
            distance = float(distance) if distance else 0.5
            if 0.1 <= distance <= 6.0:
                metadata["distance_m"] = distance
                break
            print("Distance should be between 0.1 and 6.0 meters")
        except ValueError:
            print("Please enter a valid number")
    
    # Posture
    posture = input("Enter posture (sitting/standing/lying) [sitting]: ").strip().lower()
    metadata["posture"] = posture if posture in ["sitting", "standing", "lying"] else "sitting"
    
    # Environment
    environment = input("Enter environment [living_room]: ").strip()
    metadata["environment"] = environment if environment else "living_room"
    
    # Light condition
    light = input("Enter light condition (on/off) [on]: ").strip().lower()
    metadata["light_condition"] = light if light in ["on", "off"] else "on"
    
    # Subject ID
    subject = input("Enter subject ID [subject_01]: ").strip()
    metadata["subject_id"] = subject if subject else "subject_01"
    
    # Notes
    notes = input("Additional notes (optional): ").strip()
    if notes:
        metadata["notes"] = notes
    
    # Confirm
    print("\n" + "-" * 40)
    print("Metadata Summary:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")
    print("-" * 40)
    
    confirm = input("\nConfirm settings? [Y/n]: ").strip().lower()
    if confirm == 'n':
        return get_experiment_metadata()
    
    return metadata


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main function to run the data collector."""
    
    parser = argparse.ArgumentParser(
        description="LD2410 Radar Data Collector (Python Only)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List available ports
  python ld2410_collector.py --list-ports
  
  # Test radar connection
  python ld2410_collector.py --port COM3 --test-only
  
  # Collect 3 minutes of data (ESP32 passthrough at 115200)
  python ld2410_collector.py --port COM3 --duration 180 --distance 0.5
  
  # Collect with direct USB-serial adapter (256000 baud)
  python ld2410_collector.py --port COM3 --baud 256000 --duration 180
  
  # Collect with real-time plotting
  python ld2410_collector.py --port COM3 --duration 180 --realtime
  
  # Run diagnostic if having issues
  python ld2410_diagnostic.py --port COM3

Hardware Setup:
  Option A: ESP32 Passthrough (DEFAULT - 115200 baud)
    Radar TX -> ESP32 GPIO27
    Radar RX -> ESP32 GPIO26
    Upload ESP32_Passthrough.ino first!
    
  Option B: USB-to-Serial Adapter (use --baud 256000)
    Radar TX -> Adapter RX
    Radar RX -> Adapter TX
    Must support 256000 baud!
        """
    )
    
    parser.add_argument("--port", "-p", type=str, default=None,
                       help="Serial port (e.g., COM3, /dev/ttyUSB0)")
    parser.add_argument("--baud", "-b", type=int, default=115200,
                       help="Baud rate (115200 for ESP32 passthrough, 256000 for direct USB-serial)")
    parser.add_argument("--duration", "-d", type=int, default=180,
                       help="Collection duration in seconds (default: 180)")
    parser.add_argument("--rate", "-r", type=int, default=10,
                       help="Sample rate in Hz (default: 10)")
    parser.add_argument("--save-path", "-s", type=str, default=r"D:\Thesis\LD2410\data",
                       help="Directory to save JSON files")
    parser.add_argument("--distance", type=float, default=None,
                       help="Radar-to-subject distance (meters)")
    parser.add_argument("--posture", type=str, choices=["sitting", "standing", "lying"],
                       help="Subject posture")
    parser.add_argument("--environment", type=str, help="Environment description")
    parser.add_argument("--light", type=str, choices=["on", "off"], help="Light condition")
    parser.add_argument("--subject", type=str, help="Subject ID")
    parser.add_argument("--interactive", "-i", action="store_true",
                       help="Interactive mode for metadata entry")
    parser.add_argument("--test-only", "-t", action="store_true",
                       help="Only test connection, don't collect")
    parser.add_argument("--list-ports", "-l", action="store_true",
                       help="List available serial ports")
    parser.add_argument("--realtime", "--rt", action="store_true",
                       help="Show real-time plot during collection")
    
    args = parser.parse_args()
    
    # Print header
    print("\n" + "=" * 60)
    print("LD2410 RADAR DATA COLLECTOR - Python Only Version")
    print("Thesis: Microwave-Based Non-Contact Vital Sign Monitoring")
    print("Author: Yan Lin Htet | Asian Institute of Technology")
    print("=" * 60 + "\n")
    
    # List ports mode
    if args.list_ports:
        list_serial_ports()
        return
    
    # Check port
    if not args.port:
        ports = list_serial_ports()
        if ports:
            args.port = input("Enter serial port to use: ").strip()
        else:
            print("[ERROR] No serial ports available!")
            return
    
    # Create collector
    collector = LD2410DataCollector(
        port=args.port,
        baud_rate=args.baud,
        save_path=args.save_path
    )
    
    # Connect
    if not collector.connect():
        return
    
    try:
        # Test mode
        if args.test_only:
            collector.radar.test_connection()
            print("\n[INFO] Trying to enable engineering mode...")
            collector.radar.enable_engineering_mode()
            time.sleep(1)
            collector.radar.test_connection()
            return
        
        # Setup radar
        if not collector.setup_radar():
            print("[WARNING] Radar setup incomplete, continuing anyway...")
        
        # Get metadata
        if args.interactive:
            metadata = get_experiment_metadata()
        else:
            metadata = {
                "distance_m": args.distance if args.distance else 0.5,
                "posture": args.posture if args.posture else "sitting",
                "environment": args.environment if args.environment else "living_room",
                "light_condition": args.light if args.light else "on",
                "subject_id": args.subject if args.subject else "subject_01"
            }
        
        # Confirm
        print(f"\nReady to collect data for {args.duration} seconds at {args.rate} Hz.")
        input("Press Enter to start (or Ctrl+C to cancel)...")
        
        # Collect
        data = collector.collect_data(args.duration, args.rate, metadata, 
                                      realtime_plot=args.realtime)
        
        # Save
        if data and data.get("samples"):
            collector.save_data(data)
        
    except KeyboardInterrupt:
        print("\n[INFO] Operation cancelled")
    
    finally:
        collector.disconnect()


if __name__ == "__main__":
    main()
