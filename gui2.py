#!/usr/bin/env python3
"""
LiDAR GUI (Tkinter + Matplotlib)
---------------------------------
Features
- Displays LiDAR points for each scan/packet in a tidy table (ttk.Treeview)
- Plots points on a 2D scatter (x,y from polar angle+distance)
- Run (continuous) and Next (step) controls
- Slider to keep a configurable number of previous scans visible (trail)
- Works with live LD19 packets over serial *or* a CSV file exported by `main.py`

CSV assumptions
- Matches rows written by main.py's `save_lidar_data`: timestamp, angle(deg), distance(m), confidence
- The GUI groups scans by identical timestamps (each LD19 packet written by `save_lidar_data` shares the same timestamp)

Serial assumptions
- Uses the same packet format as in your main.py (LD19):
  HEADER = b"\x54\x2c"  (0x54, 0x2c)
  PACKET_SIZE = 47
- One "scan" in step mode equals one packet's worth of points

Requirements
    pip install pyserial matplotlib

Run
    python lidar_gui.py

Notes
- If serial is unavailable or you just want to test, use File → Open CSV…
- Adjust default COM port / baud in the settings section below or via the toolbar.
"""

from __future__ import annotations
import csv
import math
import os
import struct
import threading
import time
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import Deque, Dict, Generator, Iterable, List, Optional, Tuple

# --- Optional imports guarded for environments without serial ---
try:
    import serial  
except Exception:  
    serial = None

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Matplotlib in Tknteer
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# =============================
# Settings 
# =============================
DEFAULT_PORT = "COM4"       # Matches main.py
DEFAULT_BAUD = 230400        # Matches main.py
PACKET_SIZE = 47             # LD19 packet size
HEADER = b"\x54\x2c"        # LD19 header

# How many scans to keep in memory (ring buffer). The slider chooses how many are visible.
MAX_BUFFERED_SCANS = 200

# =============================
# Data types
# =============================
Point = Tuple[float, float, int]  
Scan = List[Point]

@dataclass
class CsvCursor:
    """Holds CSV rows grouped by timestamp and an index for stepping."""
    scans: List[Scan]
    idx: int = 0

    def next_scan(self) -> Optional[Scan]:
        if self.idx >= len(self.scans):
            return None
        s = self.scans[self.idx]
        self.idx += 1
        return s

    def reset(self):
        self.idx = 0

# =============================
# Packet parsing (mirrors main.py logic)
# =============================

def parse_ld19_packet(packet: bytes) -> Optional[Scan]:
    """Parse a single LD19 47-byte packet into [(angle_deg, distance_m, confidence), ...].
    Returns None if header invalid.
    """
    if len(packet) != PACKET_SIZE:
        return None
    if packet[0] != 0x54 or packet[1] != 0x2C:
        return None
    sample_qty = packet[2]
    start_angle = struct.unpack('<H', packet[3:5])[0] / 100.0
    end_angle   = struct.unpack('<H', packet[43:45])[0] / 100.0

    angle_diff = (end_angle - start_angle)
    if angle_diff < 0:
        angle_diff += 360
    angle_step = angle_diff / (sample_qty - 1) if sample_qty > 1 else 0

    points: Scan = []
    for i in range(sample_qty):
        idx = 5 + i * 3
        if idx + 2 < len(packet):
            distance_m = struct.unpack('<H', packet[idx:idx+2])[0] / 1000.0
            confidence = packet[idx+2]
            angle = start_angle + angle_step * i
            if angle >= 360:
                angle -= 360
            points.append((angle, distance_m, confidence))
    return points


def read_one_packet(ser) -> Optional[bytes]:
    """Blocking read of a single 47-byte LD19 packet (looking for header)."""
    if ser is None:
        return None
    while True:
        b = ser.read(1)
        if not b:
            return None
        if b == HEADER[:1]:
            nb = ser.read(1)
            if nb == HEADER[1:]:
                rest = ser.read(PACKET_SIZE - 2)
                if len(rest) == PACKET_SIZE - 2:
                    return b + nb + rest

# =============================
# CSV helpers
# =============================

def load_csv_scans(path: str) -> CsvCursor:
    """Load CSV rows and group into scans by identical timestamp.
    Expected columns per row: timestamp, angle_deg, distance_m, confidence.
    If there is a header row, it will be skipped.
    """
    scans_by_ts: Dict[str, Scan] = defaultdict(list)
    with open(path, 'r', newline='') as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is None:
            return CsvCursor(scans=[])

        # Detect and handle header row heuristically
        def looks_like_header(row: List[str]) -> bool:
            joined = ",".join(s.lower() for s in row)
            return any(k in joined for k in ["timestamp", "angle", "distance", "confidence"]) or not _row_is_numeric(row)

        if first and looks_like_header(first):
            # skip header, proceed
            pass
        else:
            # process as data
            _try_add_row_to_groups(first, scans_by_ts)

        for row in reader:
            _try_add_row_to_groups(row, scans_by_ts)

    # Order scans by timestamp ascending
    ordered_ts = sorted(scans_by_ts.keys(), key=lambda s: float(s))
    scans = [scans_by_ts[ts] for ts in ordered_ts]
    return CsvCursor(scans=scans)


def _row_is_numeric(row: List[str]) -> bool:
    try:
        float(row[0]); float(row[1]); float(row[2]); float(row[3])
        return True
    except Exception:
        return False


def _try_add_row_to_groups(row: List[str], groups: Dict[str, Scan]):
    if not row:
        return
    try:
        ts, angle, dist, conf = row[0], float(row[1]), float(row[2]), int(float(row[3]))
        groups[ts].append((angle, dist, conf))
    except Exception:
        # ignore malformed rows
        return

# =============================
# GUI
# =============================
class LidarGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("LiDAR Viewer – Table + Plot + Trail")
        self.root.geometry("1100x700")

        # State
        self.mode = tk.StringVar(value="csv") 
        self.port = tk.StringVar(value=DEFAULT_PORT)
        self.baud = tk.IntVar(value=DEFAULT_BAUD)
        self.running = False
        self.trail_k = tk.IntVar(value=3)  

        self.csv_cursor: Optional[CsvCursor] = None
        self.serial_handle = None

        # buffer of recent scans (each is List[(angle, dist, conf)])
        self.recent_scans: Deque[Scan] = deque(maxlen=MAX_BUFFERED_SCANS)

        self._build_menu()
        self._build_toolbar()
        self._build_body()

        # timer handle for run loop
        self._after_id = None

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        filemenu = tk.Menu(menubar, tearoff=0)
        filemenu.add_command(label="Open CSV…", command=self.open_csv)
        filemenu.add_separator()
        filemenu.add_command(label="Quit", command=self.root.quit)
        menubar.add_cascade(label="File", menu=filemenu)
        self.root.config(menu=menubar)

    def _build_toolbar(self):
        bar = ttk.Frame(self.root, padding=6)
        bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(bar, text="Mode:").pack(side=tk.LEFT)
        ttk.Radiobutton(bar, text="CSV", variable=self.mode, value="csv", command=self._on_mode_change).pack(side=tk.LEFT)
        ttk.Radiobutton(bar, text="Serial", variable=self.mode, value="serial", command=self._on_mode_change).pack(side=tk.LEFT)

        self.port_entry = ttk.Entry(bar, textvariable=self.port, width=10)
        self.baud_entry = ttk.Entry(bar, textvariable=self.baud, width=8)
        ttk.Label(bar, text="Port:").pack(side=tk.LEFT, padx=(12, 2))
        self.port_entry.pack(side=tk.LEFT)
        ttk.Label(bar, text="Baud:").pack(side=tk.LEFT, padx=(8, 2))
        self.baud_entry.pack(side=tk.LEFT)

        ttk.Button(bar, text="Run", command=self.on_run).pack(side=tk.LEFT, padx=10)
        ttk.Button(bar, text="Stop", command=self.on_stop).pack(side=tk.LEFT)
        ttk.Button(bar, text="Next", command=self.on_next).pack(side=tk.LEFT, padx=(10, 0))

        # Trail slider
        ttk.Label(bar, text="Trail scans:").pack(side=tk.LEFT, padx=(16, 4))
        self.trail_slider = ttk.Scale(bar, from_=0, to=20, orient=tk.HORIZONTAL, command=self._on_trail_change)
        self.trail_slider.set(self.trail_k.get())
        self.trail_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0,10))

        ttk.Button(bar, text="Clear", command=self._clear_scans).pack(side=tk.LEFT)

    def _build_body(self):
        body = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True)

        # Left: plot
        plot_frame = ttk.Frame(body)
        self.fig = Figure(figsize=(5, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_aspect('equal', adjustable='datalim')
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.grid(True, alpha=0.3)
        self._update_plot_limits()

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        body.add(plot_frame, weight=3)

        # Right: table
        table_frame = ttk.Frame(body)
        cols = ("angle_deg", "distance_m", "confidence")
        self.tree = ttk.Treeview(table_frame, columns=cols, show='headings', height=26)
        self.tree.heading("angle_deg", text="Angle (deg)")
        self.tree.heading("distance_m", text="Distance (m)")
        self.tree.heading("confidence", text="Confidence")
        self.tree.column("angle_deg", width=100, anchor=tk.E)
        self.tree.column("distance_m", width=100, anchor=tk.E)
        self.tree.column("confidence", width=90, anchor=tk.E)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        body.add(table_frame, weight=2)

    # ---------- Event handlers ----------
    def _on_mode_change(self):
        if self.mode.get() == 'serial':
            if serial is None:
                messagebox.showerror("Serial not available", "pyserial is not installed. Run: pip install pyserial")
                self.mode.set('csv')
                return
    
        self._clear_scans()

    def on_run(self):
        if self.running:
            return
        self.running = True
        self._schedule_next_step()

    def on_stop(self):
        self.running = False
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

    def on_next(self):
        self._step_once()

    def _on_trail_change(self, _):
        self.trail_k.set(int(self.trail_slider.get()))
        self._redraw_plot()

    def open_csv(self):
        path = filedialog.askopenfilename(title="Open CSV", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.csv_cursor = load_csv_scans(path)
            if len(self.csv_cursor.scans) == 0:
                messagebox.showwarning("Empty", "No scans found in this CSV.")
            else:
                self.mode.set('csv')
                self._clear_scans()
                messagebox.showinfo("Loaded", f"Loaded {len(self.csv_cursor.scans)} scans from CSV.")
        except Exception as e:
            messagebox.showerror("CSV Error", f"Failed to load CSV: {e}")

    # ---------- Run loop ----------
    def _schedule_next_step(self):
        if not self.running:
            return
        self._step_once()

        self._after_id = self.root.after(50, self._schedule_next_step)  # 20 Hz

    def _step_once(self):
        scan: Optional[Scan] = None
        if self.mode.get() == 'csv':
            if self.csv_cursor is None:
                # If a default example is present alongside this file, try to load it automatically
                default = os.path.join(os.path.dirname(__file__), 'data2.csv')
                if os.path.exists(default):
                    try:
                        self.csv_cursor = load_csv_scans(default)
                    except Exception:
                        pass
            if self.csv_cursor is not None:
                scan = self.csv_cursor.next_scan()
                if scan is None and self.running:
                    self.on_stop()
                    messagebox.showinfo("Done", "Reached end of CSV scans.")
        else:  # serial mode
            scan = self._read_one_serial_scan()

        if scan:
            self._append_scan_and_display(scan)

    def _read_one_serial_scan(self) -> Optional[Scan]:
        # Open lazily
        if self.serial_handle is None:
            try:
                self.serial_handle = serial.Serial(self.port.get(), int(self.baud.get()), timeout=1)
            except Exception as e:
                messagebox.showerror("Serial error", f"Unable to open serial port: {e}")
                self.mode.set('csv')
                return None
        try:
            pkt = read_one_packet(self.serial_handle)
            if not pkt:
                return None
            return parse_ld19_packet(pkt)
        except Exception as e:
            messagebox.showerror("Serial read error", str(e))
            return None

    # ---------- Display helpers ----------
    def _append_scan_and_display(self, scan: Scan):
        self.recent_scans.append(scan)
        self._populate_table(scan)
        self._redraw_plot()

    def _populate_table(self, scan: Scan):
        self.tree.delete(*self.tree.get_children())
        for angle, dist, conf in scan:
            self.tree.insert('', tk.END, values=(f"{angle:.2f}", f"{dist:.3f}", f"{conf}"))

    def _redraw_plot(self):
        self.ax.clear()
        self.ax.set_aspect('equal', adjustable='datalim')
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.grid(True, alpha=0.3)

        k = min(self.trail_k.get(), len(self.recent_scans))
        if k > 0:
            # Plot last k scans with fading alpha
            scans_to_draw = list(self.recent_scans)[-k:]
            base_alpha = 0.9
            if k > 1:
                alpha_step = (base_alpha - 0.2) / max(k - 1, 1)
            else:
                alpha_step = 0

            for i, scan in enumerate(scans_to_draw):
                alpha = max(0.2, base_alpha - i * alpha_step)
                xs, ys = self._scan_to_xy(scan)
                self.ax.scatter(xs, ys, s=8, alpha=alpha)

        self._update_plot_limits()
        self.canvas.draw()

    def _scan_to_xy(self, scan: Scan) -> Tuple[List[float], List[float]]:
        xs, ys = [], []
        for angle_deg, dist_m, _ in scan:
            rad = math.radians(angle_deg)
            x = dist_m * math.cos(rad)
            y = dist_m * math.sin(rad)
            xs.append(x)
            ys.append(y)
        return xs, ys

    def _update_plot_limits(self):
        # Keep a reasonable view window; autoscale to data if present, else a default range
        if self.recent_scans:
            all_x, all_y = [], []
            for scan in self.recent_scans:
                xs, ys = self._scan_to_xy(scan)
                all_x.extend(xs)
                all_y.extend(ys)
            if all_x and all_y:
                min_x, max_x = min(all_x), max(all_x)
                min_y, max_y = min(all_y), max(all_y)
                pad = 0.1 * max(1e-6, max(max_x - min_x, max_y - min_y))
                self.ax.set_xlim(min_x - pad, max_x + pad)
                self.ax.set_ylim(min_y - pad, max_y + pad)
                return
        # default view
        self.ax.set_xlim(-5, 5)
        self.ax.set_ylim(-5, 5)

    def _clear_scans(self):
        self.recent_scans.clear()
        self.tree.delete(*self.tree.get_children())
        self._redraw_plot()

    def close(self):
        try:
            if self.serial_handle is not None:
                self.serial_handle.close()
        except Exception:
            pass


def main():
    root = tk.Tk()
    style = ttk.Style(root)
    # Use a nicer theme if available
    try:
        if 'clam' in style.theme_names():
            style.theme_use('clam')
    except Exception:
        pass

    app = LidarGUI(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.close(), root.destroy()))
    root.mainloop()


if __name__ == '__main__':
    main()
