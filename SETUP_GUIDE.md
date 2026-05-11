# 📋 LD2410 Radar Data Collection - Python Only Guide
## Microwave-Based Non-Contact Vital Sign Monitoring

---

## 🎯 Overview

This system collects AND visualizes radar data using **Python only** - no complex Arduino code needed!

**Features:**
- Direct radar communication via Python
- Real-time data collection with JSON output
- Comprehensive visualization and plotting
- Signal processing (filtering, FFT)
- Automatic respiration rate estimation

**Two Hardware Options:**
1. **Option A:** USB-to-Serial Adapter → Direct connection to LD2410 (Recommended)
2. **Option B:** ESP32 Passthrough → ESP32 acts as simple bridge (uses minimal 20-line sketch)

---

## 📁 File Structure

```
D:\Thesis\LD2410\
├── ld2410_collector.py          # Data collection script
├── ld2410_visualizer.py         # Visualization & analysis script
├── requirements.txt             # Python dependencies
├── ESP32_Passthrough\           # (Optional) Minimal ESP32 sketch
│   └── ESP32_Passthrough.ino
├── data\                        # JSON output files
│   ├── session_20250124_143022.json
│   ├── plots\                   # Saved plot images
│   │   ├── session_20250124_143022_dashboard.png
│   │   └── ...
│   └── analysis_results.csv     # Batch analysis results
└── SETUP_GUIDE.md               # This file
```

---

## 🔧 OPTION A: USB-to-Serial Adapter (Advanced)

### What You Need:
- USB-to-Serial adapter (CP2102 or CH340 that supports **256000 baud**)
- 4 jumper wires

### Wiring:
```
LD2410          USB-to-Serial Adapter
┌─────────┐     ┌─────────────────────┐
│ VCC ────│─────│── 5V (or VCC)       │
│ GND ────│─────│── GND               │
│ TX  ────│─────│── RX                │
│ RX  ────│─────│── TX                │
└─────────┘     └─────────────────────┘
                         │
                         │ USB Cable
                         ▼
                    [Computer]
```

### Run:
```cmd
python ld2410_collector.py --port COM3 --baud 256000 --duration 180
```

---

## 🔧 OPTION B: ESP32 Passthrough (RECOMMENDED)

### What You Need:
- ESP32-WROOM-32D
- 4 jumper wires

### Wiring:
```
LD2410          ESP32
┌─────────┐     ┌─────────────────────┐
│ VCC ────│─────│── 5V                │
│ GND ────│─────│── GND               │
│ TX  ────│─────│── GPIO27 (RX)       │
│ RX  ────│─────│── GPIO26 (TX)       │
└─────────┘     └─────────────────────┘
                         │
                         │ USB Cable
                         ▼
                    [Computer]
```

### Upload the Passthrough Sketch:
1. Open `ESP32_Passthrough.ino` in Arduino IDE
2. Select your ESP32 board and port
3. Upload (this is only 30 lines of code!)
4. Open Serial Monitor at 115200 to verify: "ESP32 LD2410 Passthrough Ready"

### Run (default 115200 baud):
```cmd
python ld2410_collector.py --port COM3 --duration 180
```

---

## 💻 STEP-BY-STEP SETUP

### Step 1: Install Python
1. Download Python 3.10+ from https://www.python.org/
2. ✅ Check "Add Python to PATH" during installation
3. Verify: `python --version`

### Step 2: Install Dependencies
```cmd
pip install pyserial
```

### Step 3: Create Folders
```cmd
mkdir D:\Thesis\LD2410\data
```

### Step 4: Copy Files
Copy `ld2410_collector.py` to `D:\Thesis\LD2410\`

### Step 5: Connect Hardware
Connect your radar using Option A or B above.

### Step 6: Find Your Serial Port
```cmd
cd D:\Thesis\LD2410
python ld2410_collector.py --list-ports
```

Output example:
```
=== Available Serial Ports ===
  COM3: Silicon Labs CP210x USB to UART Bridge
  COM4: USB-SERIAL CH340
==============================
```

### Step 7: Test Connection
```cmd
python ld2410_collector.py --port COM3 --test-only
```

Expected output:
```
[INFO] Connecting to LD2410 on COM3 at 256000 baud...
[OK] Connected to COM3
[INFO] Testing radar connection...
[OK] Radar connection successful!
     Target State: Stationary target
     Engineering Mode: YES
     Stationary Distance: 50 cm
     Stationary Energy: 67
     Gate Energies: [15, 67, 45, 23, 10, 3, 1, 0, 0]
```

### Step 8: Collect Data
```cmd
# Quick collection (3 minutes)
python ld2410_collector.py --port COM3 --duration 180 --distance 0.5 --posture sitting

# Or interactive mode
python ld2410_collector.py --port COM3 --duration 180 --interactive
```

---

## 📊 Command Line Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--port` | `-p` | (required) | Serial port (COM3, /dev/ttyUSB0) |
| `--baud` | `-b` | 256000 | Baud rate |
| `--duration` | `-d` | 180 | Collection time (seconds) |
| `--rate` | `-r` | 10 | Sample rate (Hz) |
| `--save-path` | `-s` | D:\Thesis\LD2410\data | Output directory |
| `--distance` | | 0.5 | Subject distance (meters) |
| `--posture` | | sitting | sitting/standing/lying |
| `--environment` | | living_room | Room description |
| `--light` | | on | on/off |
| `--subject` | | subject_01 | Subject ID |
| `--interactive` | `-i` | | Interactive metadata entry |
| `--test-only` | `-t` | | Test connection only |
| `--list-ports` | `-l` | | List serial ports |

---

## 📝 Example Commands

```cmd
# List available ports
python ld2410_collector.py -l

# Test connection
python ld2410_collector.py -p COM3 -t

# Collect 1 minute at 20 Hz
python ld2410_collector.py -p COM3 -d 60 -r 20

# Full experiment with all metadata
python ld2410_collector.py -p COM3 -d 180 --distance 0.5 --posture sitting --environment living_room --light on --subject subject_01

# Interactive mode (prompts for all settings)
python ld2410_collector.py -p COM3 -d 180 -i
```

---

## 📄 Output JSON Format

```json
{
  "session_info": {
    "session_id": "session_20250124_143022",
    "start_time": "2025-01-24T14:30:22.123456",
    "end_time": "2025-01-24T14:33:22.654321",
    "duration_seconds": 180,
    "actual_duration_seconds": 180.12,
    "target_sample_rate_hz": 10,
    "actual_sample_rate_hz": 9.95,
    "total_samples": 1791,
    "radar_model": "HLK-LD2410",
    "frequency_ghz": 24,
    "distance_m": 0.5,
    "posture": "sitting",
    "environment": "living_room",
    "light_condition": "on",
    "subject_id": "subject_01"
  },
  "samples": [
    {
      "t": 0,            // timestamp (ms)
      "s": 2,            // target state
      "md": 0,           // moving distance (cm)
      "me": 0,           // moving energy
      "sd": 50,          // stationary distance (cm)
      "se": 67,          // stationary energy
      "dd": 50,          // detection distance (cm)
      "mg": [0,0,0,0,0,0,0,0,0],       // moving gates
      "sg": [15,67,45,23,10,3,1,0,0],  // stationary gates ← USE THIS!
      "eng": true        // engineering mode
    }
  ]
}
```

### Key Data for Respiration Detection:
- **`sg` (stationary_energy_gates)**: Array of 9 energy values
- Focus on the gate matching your distance:
  - Gate 0: 0-75 cm
  - Gate 1: 75-150 cm
  - etc.
- Energy fluctuations in these gates = chest movement = breathing!

---

## 🔬 How It Works

### 1. Serial Connection
Python connects to LD2410 via serial port at 256000 baud.

### 2. Engineering Mode
Script sends commands to enable Engineering Mode:
```
Enable Config → Enable Engineering → End Config
```
This gives us energy values for 9 distance gates (instead of just presence/distance).

### 3. Frame Parsing
LD2410 sends data frames continuously:
```
[Header: F4 F3 F2 F1] [Length] [Data Type] [AA] [Data...] [End: F8 F7 F6 F5]
```
Python parses these frames to extract energy values.

### 4. Sampling
Data is sampled at your specified rate (default 10 Hz) and stored with timestamps.

### 5. JSON Export
All samples + metadata saved to JSON file for later analysis.

---

## ⚠️ Troubleshooting

### "0 samples, many errors" Problem
This means the radar frames are not being parsed correctly.

**Run the diagnostic tool first:**
```cmd
python ld2410_diagnostic.py --port COM3
```

**Common causes and fixes:**

1. **Wrong baud rate**
   - ESP32 passthrough: Use default 115200 (no --baud needed)
   - Direct USB-serial: Use --baud 256000
   ```cmd
   # For ESP32:
   python ld2410_collector.py --port COM3 --duration 60
   
   # For direct USB-serial:
   python ld2410_collector.py --port COM3 --baud 256000 --duration 60
   ```

2. **ESP32 passthrough not uploaded**
   - Upload `ESP32_Passthrough.ino` to ESP32 first
   - Open Arduino Serial Monitor (115200 baud)
   - You should see: "ESP32 LD2410 Passthrough Ready"

3. **TX/RX wires swapped**
   - Radar TX → ESP32 GPIO27 (this is ESP32's RX)
   - Radar RX → ESP32 GPIO26 (this is ESP32's TX)

4. **Radar not powered**
   - Check VCC is connected to 5V
   - Check GND is connected
   - Radar LED should be on

### "No serial ports found"
- Check USB cable connection
- Install USB driver:
  - CP2102: https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers
  - CH340: https://www.wch.cn/download/CH341SER_EXE.html

### "Failed to connect"
- Close any other program using the port (Arduino IDE, PuTTY, etc.)
- Try unplugging and replugging USB

### "No radar data received"
- Check TX/RX wiring (they should be crossed!)
- Verify LD2410 has power (LED should be on)
- Try different baud rate if using non-standard setup

### "Engineering mode not enabled"
- Some LD2410 modules may need firmware update
- Try running test multiple times
- Data will still work, but without per-gate energy values

### "Constant values / no variation"
- Make sure subject is in front of radar
- Subject should be within 0.5-1.0m
- Try moving slightly to confirm radar detects movement

---

## 🚀 Next Steps After Data Collection

1. **Load JSON in Python:**
```python
import json

with open('D:/Thesis/LD2410/data/session_20250124_143022.json') as f:
    data = json.load(f)

samples = data['samples']
print(f"Loaded {len(samples)} samples")
```

2. **Extract respiration signal:**
```python
import numpy as np

# Get stationary energy from gate 0 (0-75cm)
energy = [s['sg'][0] for s in samples]
timestamps = [s['t'] / 1000.0 for s in samples]  # Convert to seconds

# This energy signal contains respiration information!
```

3. **Apply signal processing (see your thesis Chapter 3)**
- Bandpass filter (0.1-0.5 Hz for respiration)
- FFT to find dominant frequency
- Kalman filtering for noise reduction

---

## 📞 Support

If you have issues:
1. Run `--test-only` to diagnose
2. Check wiring connections
3. Verify baud rate matches your hardware setup

---

*Thesis: Microwave-Based Non-Contact Vital Sign Monitoring*  
*Asian Institute of Technology | January 2025*

---

## 📊 DATA VISUALIZATION

After collecting data, use `ld2410_visualizer.py` to analyze and plot your data.

### Install Visualization Dependencies
```cmd
pip install matplotlib numpy scipy
```

Or install all at once:
```cmd
pip install -r requirements.txt
```

### Basic Visualization Commands

```cmd
cd D:\Thesis\LD2410

# View dashboard (recommended - shows everything)
python ld2410_visualizer.py --file data\session_20250124_143022.json

# View raw signals
python ld2410_visualizer.py --file data\session_20250124_143022.json --plot raw

# View all 9 gate energies
python ld2410_visualizer.py --file data\session_20250124_143022.json --plot gates

# View respiration analysis
python ld2410_visualizer.py --file data\session_20250124_143022.json --plot respiration

# Generate all plots and save as images
python ld2410_visualizer.py --file data\session_20250124_143022.json --plot all --save-plots

# Batch process entire folder
python ld2410_visualizer.py --folder data --batch --save-plots
```

### Visualization Options

| Option | Short | Description |
|--------|-------|-------------|
| `--file` | `-f` | Path to JSON data file |
| `--folder` | | Path to folder with JSON files |
| `--plot` | `-p` | Plot type: raw, gates, respiration, dashboard, all |
| `--gate` | `-g` | Specific gate to analyze (0-8) |
| `--save-plots` | `-s` | Save plots as PNG images |
| `--batch` | `-b` | Process all files in folder |
| `--output` | `-o` | Output directory for plots |

### Plot Types Explained

1. **Dashboard** (`--plot dashboard`)
   - Complete overview with all key information
   - Session info, results, heatmap
   - Raw signal, filtered signal, FFT
   - Target state and distance

2. **Raw Signals** (`--plot raw`)
   - Stationary energy over time
   - Moving energy over time
   - Target detection state
   - Distance measurements

3. **Gate Energies** (`--plot gates`)
   - 3x3 grid showing all 9 distance gates
   - Subject's gate highlighted in green
   - Useful to see which gate has best signal

4. **Respiration Analysis** (`--plot respiration`)
   - Raw signal from subject's gate
   - Kalman filtered signal
   - Bandpass filtered (respiration band)
   - FFT spectrum with peak detection
   - Estimated respiration rate

### Example Output

```
============================================================
LD2410 RADAR DATA VISUALIZER
============================================================

[INFO] Loading: D:\Thesis\LD2410\data\session_20250124_143022.json
[OK] Loaded 1800 samples (180.0s at 10.0 Hz)

[RESULT] Estimated Respiration Rate: 14.3 breaths/min

[OK] Saved: D:\Thesis\LD2410\data\plots\session_20250124_143022_dashboard.png
```

---

## 🔬 SIGNAL PROCESSING EXPLANATION

### 1. Bandpass Filter (0.1-0.5 Hz)
Isolates respiration frequency range:
- 0.1 Hz = 6 breaths/min (minimum normal)
- 0.5 Hz = 30 breaths/min (maximum normal)

### 2. Kalman Filter
Smooths noisy radar signal while preserving trends:
- Reduces random fluctuations
- Maintains signal shape
- Good for real-time processing

### 3. FFT (Fast Fourier Transform)
Converts time-domain signal to frequency-domain:
- Shows dominant frequencies
- Peak in 0.1-0.5 Hz range = respiration rate
- Peak in 0.8-2.0 Hz range = heart rate (if detectable)

### 4. Respiration Rate Calculation
```
Respiration Rate (BPM) = Peak Frequency (Hz) × 60
```

Example: Peak at 0.25 Hz → 0.25 × 60 = 15 breaths/min

---

## 📈 INTERPRETING YOUR DATA

### Good Signal Characteristics:
- Clear oscillation in raw signal
- Strong peak in FFT at ~0.2-0.3 Hz
- Consistent energy values (not constant at 0 or 100)
- Engineering mode = true

### Problem Signs:
- Flat/constant energy values → Radar not detecting subject
- Noisy/random signal → Subject too far or too much movement
- No clear FFT peak → Poor signal quality
- Engineering mode = false → Commands not working

### Tips for Better Data:
1. Subject should be still (breathing normally)
2. Radar pointed at chest
3. Distance 0.5-1.0m works best
4. Avoid metallic objects between radar and subject
5. Collect at least 60 seconds for good FFT resolution
