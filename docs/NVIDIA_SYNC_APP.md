# Launching HELIX from NVIDIA Sync & 1-Click Windows Launchers

This guide covers three 1-click ways to launch HELIX:

1. **NVIDIA Sync Custom Application** (1-click inside NVIDIA Sync to open remote DGX Spark HELIX on `http://localhost:8094/`).
2. **Windows Spark Launcher** (`scripts/launch_helix_spark.ps1`) — opens the NVIDIA Sync SSH tunnel (`nathanPC` / `192.168.68.63`) and launches the browser.
3. **Windows Local RTX 5090 Launcher** (`scripts/launch_helix_5090.ps1`) — starts `scripts/serve_compressed_5090.py` (`127.0.0.1:8000`) + HELIX UI (`http://127.0.0.1:8094/`) on your local RTX 5090.

---

## 1. Prerequisites

- **DGX Spark** deployed with `scripts/spark_deploy.ps1` (installs `helix.service` on port `8094`, `llama.service` on port `8091`, and passwordless `systemctl start helix.service` via `/etc/sudoers.d/helix-services`).
- **NVIDIA Sync** connected to your DGX Spark:
  - SSH host alias: `nathanPC` (`spark-a2c8.local`, fallback LAN IP `192.168.68.63`)
  - Remote user: `nollspark`
  - Identity key: `C:\Users\natha\AppData\Local\NVIDIA Corporation\Sync\config\nvsync.key`
  - SSH config: `C:\Users\natha\AppData\Local\NVIDIA Corporation\Sync\config\ssh_config`
- Remote repo synced to `~/helix` on Spark (so `~/helix/scripts/nvidia_sync_helix.sh` is present and executable).

---

## 2. Step-by-Step: NVIDIA Sync Custom Application (1-Click Spark UI)

Configure HELIX once in **NVIDIA Sync** so you can launch it with a single click directly from the NVIDIA Sync dashboard:

1. Open **NVIDIA Sync** on Windows and select your DGX Spark device (`nathanPC`).
2. Open **Settings** -> **Custom Apps** (or **Add Custom App**).
3. Enter the following exact values:

| Field | Value |
| --- | --- |
| **App Name** | `HELIX` |
| **App Type** | Web App (Port Forward) |
| **Remote Port** | `8094` |
| **Local Port** | `8094` |
| **URL** | `http://localhost:8094/` |
| **Launch Command** | `bash ~/helix/scripts/nvidia_sync_helix.sh --port 8094` |
| **Auto-open in browser** | Enabled |

4. Click **Save**.
5. Click **HELIX** in NVIDIA Sync:
   - NVIDIA Sync runs `bash ~/helix/scripts/nvidia_sync_helix.sh --port 8094` over SSH on Spark.
   - The script verifies `http://127.0.0.1:8094/health` (starting `systemd` `helix.service` automatically if stopped).
   - NVIDIA Sync forwards `localhost:8094` <-> `Spark:8094` and opens `http://localhost:8094/` in your browser.
   - Closing the app in NVIDIA Sync cleanly ends the forwarded session without stopping `helix.service`.

> **Tip**: If you only want NVIDIA Sync to attach to an already-running `helix.service` without running a launch command, leave **Launch Command** blank and keep **Remote Port** = `8094`, **Local Port** = `8094`, and **URL** = `http://localhost:8094/`.

---

## 3. 1-Click Windows Launcher for Remote Spark (PowerShell)

If you prefer launching from PowerShell, Windows Terminal, or a Desktop shortcut without opening the NVIDIA Sync UI:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/launch_helix_spark.ps1
```

Useful options:

```powershell
# Use direct LAN IP (192.168.68.63) if mDNS (spark-a2c8.local) is unavailable
powershell -ExecutionPolicy Bypass -File scripts/launch_helix_spark.ps1 -UseFallbackIp

# Forward to a different local port (e.g. if local 8094 is busy)
powershell -ExecutionPolicy Bypass -File scripts/launch_helix_spark.ps1 -LocalPort 18094

# Safe dry-run (prints resolved SSH command and JSON plan without connecting)
powershell -ExecutionPolicy Bypass -File scripts/launch_helix_spark.ps1 -DryRun
```

The script automatically:
- Uses `C:\Users\natha\AppData\Local\NVIDIA Corporation\Sync\config\nvsync.key` and `ssh_config`.
- Runs `bash ~/helix/scripts/nvidia_sync_helix.sh --ensure-only --port 8094` on Spark (falling back from `nathanPC` to `nollspark@192.168.68.63` if needed).
- Forwards `127.0.0.1:8094` -> `127.0.0.1:8094`, waits for `/health`, opens `http://127.0.0.1:8094/`, and closes the tunnel cleanly on `Ctrl+C`.

---

## 4. 1-Click Windows Launcher for Local RTX 5090 (PowerShell)

To run HELIX 100% locally on your Windows RTX 5090 using the Blackwell venv (`C:\Users\natha\.venvs\helix-blackwell\Scripts\python.exe`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/launch_helix_5090.ps1 -ModelDir D:\models\Qwen4-35B-A3B-E8
```

Useful options:

```powershell
# Safe zero-GPU dry-run (verifies paths, ports, and command lines as JSON)
powershell -ExecutionPolicy Bypass -File scripts/launch_helix_5090.ps1 -DryRun

# Switch KV cache mode (fractal100m or e8kv) and skip auto-opening browser
powershell -ExecutionPolicy Bypass -File scripts/launch_helix_5090.ps1 -ModelDir D:\models\Qwen4-35B-A3B-E8 -KvMode e8kv -NoBrowser
```

The script starts `scripts/serve_compressed_5090.py` on `http://127.0.0.1:8000`, waits for `/health`, starts the HELIX UI (`python -m qwen_learning serve`) on `http://127.0.0.1:8094/`, opens your browser, and stops both processes cleanly on `Ctrl+C`.

---

## 5. Troubleshooting

- **mDNS lookup fails for `nathanPC` / `spark-a2c8.local`**: Run `scripts/launch_helix_spark.ps1 -UseFallbackIp` to connect directly to `nollspark@192.168.68.63`.
- **Port `8094` already in use locally**: Pass `-LocalPort 18094` to `launch_helix_spark.ps1` (or `-UiPort 8095` to `launch_helix_5090.ps1`).
- **Check Spark services over SSH**:
  ```powershell
  ssh -F "C:\Users\natha\AppData\Local\NVIDIA Corporation\Sync\config\ssh_config" nathanPC "systemctl is-active helix.service llama.service && curl -fsS http://127.0.0.1:8094/health"
  ```
- **Verify remote helper script without side effects**:
  ```bash
  bash ~/helix/scripts/nvidia_sync_helix.sh --dry-run
  ```
