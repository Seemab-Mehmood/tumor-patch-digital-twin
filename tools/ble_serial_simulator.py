"""Standalone BLE / USB-Serial Wearable Tumor Patch Hardware Simulator CLI.

Streams CRC-16 protected 80-byte binary frames emulating an epidermal hardware patch
(Analog Devices AD5940 multi-frequency EIS + AFE4960 660/850 nm optical StO2 +
3-axis MEMS IMU) directly into the Digital Twin's `/api/ingest/hardware` endpoint.

Usage:
    python tools/ble_serial_simulator.py --url http://127.0.0.1:8000 --hz 10 --burst
"""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
import sys
import time
import urllib.request
import json

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hardware_ingest import BLESerialPatchSimulator, pack_ble_packet


def run_bridge(
    base_url: str = "http://127.0.0.1:8000",
    hz: float = 10.0,
    duration_s: float = 0.0,
    device_id: str = "AD5940-BLE-EXT-01",
    transport: str = "BLE_GATT",
    motion_burst: bool = False,
) -> None:
    sim = BLESerialPatchSimulator(device_id=device_id)
    sim.motion_burst = motion_burst
    endpoint = base_url.rstrip("/") + "/api/ingest/hardware"
    period = 1.0 / max(1.0, hz)
    t0 = time.perf_counter()

    print(f"[BLE/Serial Bridge] Streaming {device_id} ({transport}) -> {endpoint} at {hz:.1f} Hz")
    sent = 0
    try:
        while True:
            elapsed = time.perf_counter() - t0
            if duration_s > 0.0 and elapsed >= duration_s:
                break

            pkt = sim.generate_packet(
                wall_time_s=elapsed,
                mean_oxygen=0.62 + 0.08 * (1.0 if (int(elapsed) % 20) < 10 else -1.0),
                mean_ecm_kpa=10.5 + 0.05 * elapsed,
                prolif_fraction=0.58,
                necrotic_fraction=0.14,
            )
            pkt.transport = transport
            pkt.simulated = False
            wire_b64 = base64.b64encode(pack_ble_packet(pkt)).decode("ascii")
            body = json.dumps(
                {
                    "device_id": device_id,
                    "transport": transport,
                    "packet_b64": wire_b64,
                }
            ).encode("utf-8")

            req = urllib.request.Request(
                endpoint,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                sent += 1
                if sent % max(1, int(hz)) == 0:
                    hw = data.get("hardware", {})
                    print(
                        f"  seq={pkt.seq:4d} | phi50={hw.get('clean_phase_50khz_deg', 0):.2f} deg "
                        f"| StO2={hw.get('clean_sto2_pct', 0):.1f}% "
                        f"| IMU rej={hw.get('motion_rejection_db', 0):.1f} dB "
                        f"| contact={hw.get('contact_status', 'GOOD')}"
                    )

            sleep_s = max(0.005, period - (time.perf_counter() - t0 - elapsed))
            time.sleep(sleep_s)
    except KeyboardInterrupt:
        print(f"\n[BLE/Serial Bridge] Stopped cleanly after {sent} packets.")


def main() -> None:
    parser = argparse.ArgumentParser(description="BLE/Serial AD5940+StO2+IMU Hardware Patch Simulator")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Digital Twin server URL")
    parser.add_argument("--hz", type=float, default=10.0, help="Packet streaming rate in Hz")
    parser.add_argument("--duration", type=float, default=0.0, help="Duration in seconds (0 = infinite)")
    parser.add_argument("--device-id", default="AD5940-BLE-EXT-01", help="BLE/Serial hardware ID")
    parser.add_argument("--transport", default="BLE_GATT", choices=["BLE_GATT", "SERIAL_USB"])
    parser.add_argument("--burst", action="store_true", help="Enable ambulatory IMU motion burst")
    args = parser.parse_args()
    run_bridge(
        base_url=args.url,
        hz=args.hz,
        duration_s=args.duration,
        device_id=args.device_id,
        transport=args.transport,
        motion_burst=args.burst,
    )


if __name__ == "__main__":
    main()
