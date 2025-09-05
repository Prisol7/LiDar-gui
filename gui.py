import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import time
import threading
import queue
import serial
import serial.tools.list_ports
import struct

# --- Constants ---
DEFAULT_HISTORY_FRAMES = 5
MAX_HISTORY_FRAMES = 20
MAX_DATA_GROUPS_LIVE = 200 # Max scans to keep in memory for live mode

# --- LiDAR Packet Parsing Logic (from main.py) ---
PACKET_SIZE = 47
HEADER = b'\x54\x2c'

def parse_ld19_packet(packet):
    """
    Parse a 47-byte LD19 packet and return a list of (angle, distance, confidence) tuples.
    """
    if len(packet) != PACKET_SIZE:
        return None
    
    try:
        header, ver_len, speed, start_angle, _, end_angle, _, timestamp, _ = struct.unpack('<HHH H 12s H 12s H B', packet)
        
        if header != 0x2c54:
            return None
            
        points = []
        
        # Calculate angle step
        angle_diff = (end_angle - start_angle) if end_angle > start_angle else (end_angle + 36000 - start_angle)
        step = angle_diff / 11.0 if angle_diff > 0 else 0

        for i in range(12):
            offset = 10 + i * 3
            dist, conf = struct.unpack_from('<HB', packet, offset)
            
            angle__100 = start_angle + i * step
            angle_deg = angle__100 / 100.0
            dist_m = dist / 1000.0

            points.append((angle_deg, dist_m, conf))
            
        return points, speed # Return speed as well

    except struct.error:
        return None, None

def find_packet(ser):
    """
    Find and return the next valid 47-byte packet from LD19 over serial.
    """
    while True:
        byte = ser.read(1)
        if not byte:
            return None
        if byte == HEADER[:1]:
            next_byte = ser.read(1)
            if next_byte == HEADER[1:]:
                rest = ser.read(PACKET_SIZE - 2)
                if len(rest) == PACKET_SIZE - 2:
                    return byte + next_byte + rest

# --- Main GUI Application ---
class LidarGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("LiDAR Data Visualizer")
        self.root.geometry("1200x800")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # --- Data Storage & State ---
        self.data_groups = []
        self.current_round_index = -1
        self.is_running = False
        self.max_dist = 5.0 # Default max distance

        # --- Live Data Handling ---
        self.live_mode = False
        self.lidar_thread = None
        self.stop_event = threading.Event()
        self.data_queue = queue.Queue()

        # --- Main Layout ---
        main_pane = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(main_pane, width=400)
        main_pane.add(left_frame, weight=1)

        graph_frame = ttk.Frame(main_pane, width=800)
        main_pane.add(graph_frame, weight=3)

        # --- Controls (Top Left) ---
        controls_frame = ttk.LabelFrame(left_frame, text="Controls")
        controls_frame.pack(fill=tk.X, padx=10, pady=(10, 5))
        
        # --- File Controls ---
        file_controls = ttk.Frame(controls_frame)
        file_controls.pack(fill=tk.X, expand=True)
        self.btn_open_csv = ttk.Button(file_controls, text="Open CSV", command=self.load_csv_data)
        self.btn_open_csv.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5, pady=5)
        self.btn_prev = ttk.Button(file_controls, text="< Prev", command=self.prev_round, state=tk.DISABLED)
        self.btn_prev.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5, pady=5)
        self.btn_next = ttk.Button(file_controls, text="Next >", command=self.next_round, state=tk.DISABLED)
        self.btn_next.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5, pady=5)
        self.btn_run_stop = ttk.Button(file_controls, text="Run", command=self.toggle_run, state=tk.DISABLED)
        self.btn_run_stop.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5, pady=5)

        # --- Live Controls ---
        live_controls = ttk.LabelFrame(controls_frame, text="Live Feed")
        live_controls.pack(fill=tk.X, expand=True, padx=5, pady=5)
        ttk.Label(live_controls, text="Port:").pack(side=tk.LEFT, padx=(5,0))
        self.com_port_var = tk.StringVar()
        ports = [port.device for port in serial.tools.list_ports.comports()]
        self.com_port_combo = ttk.Combobox(live_controls, textvariable=self.com_port_var, values=ports, width=15)
        if ports:
            self.com_port_combo.current(0)
        self.com_port_combo.pack(side=tk.LEFT, padx=5, pady=5)
        self.btn_live_toggle = ttk.Button(live_controls, text="Start Live Feed", command=self.toggle_live_feed)
        self.btn_live_toggle.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5, pady=5)
        
        # --- History Slider ---
        slider_frame = ttk.Frame(controls_frame)
        slider_frame.pack(fill=tk.X, expand=True, pady=5)
        ttk.Label(slider_frame, text="History Frames:").pack(side=tk.LEFT, padx=5)
        self.history_slider = ttk.Scale(slider_frame, from_=0, to=MAX_HISTORY_FRAMES, orient=tk.HORIZONTAL, command=self.update_plot_with_history)
        self.history_slider.set(DEFAULT_HISTORY_FRAMES)
        self.history_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.history_label = ttk.Label(slider_frame, text=f"{DEFAULT_HISTORY_FRAMES}", width=3)
        self.history_label.pack(side=tk.LEFT, padx=5)

        # --- Data Table (Bottom Left) ---
        table_frame = ttk.LabelFrame(left_frame, text="Current Round Data")
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.tree = ttk.Treeview(table_frame, columns=('Timestamp', 'Angle', 'Distance', 'Confidence'), show='headings')
        self.tree.heading('Timestamp', text='Timestamp'); self.tree.heading('Angle', text='Angle (°)')
        self.tree.heading('Distance', text='Distance (m)'); self.tree.heading('Confidence', text='Confidence')
        self.tree.column('Timestamp', width=120, anchor=tk.W); self.tree.column('Angle', width=50, anchor=tk.CENTER)
        self.tree.column('Distance', width=70, anchor=tk.CENTER); self.tree.column('Confidence', width=70, anchor=tk.CENTER)
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Matplotlib Graph (Right) ---
        self.fig = plt.figure(figsize=(8, 8), facecolor='#f0f0f0')
        self.ax = self.fig.add_subplot(111, polar=True)
        self.setup_plot()
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # --- Status Bar ---
        self.status_var = tk.StringVar()
        self.status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.update_status("Ready. Open a CSV or start a live feed.")

    def setup_plot(self):
        """Initializes or resets the plot artists for efficient updates."""
        self.ax.clear()
        self.ax.set_theta_zero_location('N')
        self.ax.set_theta_direction(-1)
        self.ax.grid(True)
        self.ax.set_rmax(self.max_dist)
        self.plot_title = self.ax.set_title("LiDAR Scan", va='bottom')
        
        # Create plot artists that will be updated later
        self.history_scatters = [self.ax.scatter([], [], s=2, c='gray') for _ in range(MAX_HISTORY_FRAMES)]
        self.current_scatter = self.ax.scatter([], [], s=5, c='blue', label='Current Scan')

    def load_csv_data(self):
        """Loads and processes a CSV file."""
        if self.live_mode: self.stop_live_feed()
        
        file_path = filedialog.askopenfilename(filetypes=(("CSV files", "*.csv"), ("All files", "*.*")))
        if not file_path: return

        try:
            df = pd.read_csv(file_path, header=None, names=['timestamp', 'angle', 'distance', 'confidence'])
            self.data_groups = [group for _, group in df.groupby('timestamp')]
            
            if not self.data_groups:
                messagebox.showerror("Error", "No data groups found in CSV.")
                return

            self.max_dist = max(g['distance'].max() for g in self.data_groups if not g.empty) * 1.1
            self.current_round_index = -1
            self.root.title(f"LiDAR Data Visualizer - {file_path.split('/')[-1]}")
            self.set_csv_mode_ui(True)
            self.next_round()
            self.update_status(f"Loaded {len(self.data_groups)} scans from {file_path.split('/')[-1]}")
            
        except Exception as e:
            messagebox.showerror("Error Loading File", f"Failed to load or process file:\n{e}")
            self.reset_ui()
    
    def update_table(self, data_frame):
        """Updates the data table."""
        self.tree.delete(*self.tree.get_children())
        for _, row in data_frame.iterrows():
            self.tree.insert('', 'end', values=(
                f"{row.get('timestamp', 0):.4f}", f"{row['angle']:.2f}",
                f"{row['distance']:.3f}", f"{int(row['confidence'])}"
            ))
            
    def update_plot(self):
        """Efficiently updates the plot with current and historical data."""
        if self.current_round_index < 0 or not self.data_groups: return

        # Update historical data
        history_count = int(self.history_slider.get())
        start_index = max(0, self.current_round_index - history_count)
        
        for i in range(MAX_HISTORY_FRAMES):
            scatter_artist = self.history_scatters[i]
            hist_index = self.current_round_index - (history_count - i)
            if hist_index >= start_index and hist_index < self.current_round_index:
                df = self.data_groups[hist_index]
                theta = np.deg2rad(df['angle'])
                r = df['distance']
                scatter_artist.set_offsets(np.vstack((theta, r)).T)
                scatter_artist.set_alpha(0.1 + 0.8 * (i / history_count))
            else:
                scatter_artist.set_offsets(np.empty((0, 2))) # Hide unused artists
        
        # Update current data
        current_df = self.data_groups[self.current_round_index]
        theta = np.deg2rad(current_df['angle'])
        r = current_df['distance']
        self.current_scatter.set_offsets(np.vstack((theta, r)).T)
        
        # Update title with RPM
        rpm = 0
        if self.current_round_index > 0:
            t_now = self.data_groups[self.current_round_index]['timestamp'].iloc[0]
            t_prev = self.data_groups[self.current_round_index-1]['timestamp'].iloc[0]
            if t_now > t_prev:
                rpm = 60.0 / (t_now - t_prev)
        title_text = f"Round {self.current_round_index + 1}/{len(self.data_groups)} ({rpm:.1f} RPM)"
        self.plot_title.set_text(title_text)

        self.ax.set_rmax(self.max_dist)
        self.canvas.draw_idle()
        if not self.live_mode:
             self.update_status(f"Displaying scan {self.current_round_index + 1}/{len(self.data_groups)}. Points: {len(current_df)}")


    def update_plot_with_history(self, value):
        self.history_label.config(text=f"{int(float(value))}")
        if self.data_groups: self.update_plot()
        
    def next_round(self):
        if not self.data_groups: return
        self.current_round_index = (self.current_round_index + 1) % len(self.data_groups)
        self.update_table(self.data_groups[self.current_round_index])
        self.update_plot()

    def prev_round(self):
        if not self.data_groups: return
        self.current_round_index = (self.current_round_index - 1 + len(self.data_groups)) % len(self.data_groups)
        self.update_table(self.data_groups[self.current_round_index])
        self.update_plot()

    def run_loop(self):
        if self.is_running:
            self.next_round()
            self.root.after(100, self.run_loop)

    def toggle_run(self):
        self.is_running = not self.is_running
        if self.is_running:
            self.btn_run_stop.config(text="Stop")
            self.set_csv_mode_ui(False, running=True)
            self.run_loop()
        else:
            self.btn_run_stop.config(text="Run")
            self.set_csv_mode_ui(True)

    def toggle_live_feed(self):
        if self.live_mode: self.stop_live_feed()
        else: self.start_live_feed()

    def start_live_feed(self):
        port = self.com_port_var.get()
        if not port:
            messagebox.showerror("Error", "No COM port selected.")
            return
        
        self.set_csv_mode_ui(False) # Disable CSV controls
        self.reset_data()
        self.stop_event.clear()

        self.lidar_thread = threading.Thread(target=self.lidar_reader_thread, args=(port,), daemon=True)
        self.lidar_thread.start()
        
        self.live_mode = True
        self.btn_live_toggle.config(text="Stop Live Feed")
        self.root.after(100, self.check_lidar_queue)
        self.update_status(f"Starting live feed on {port}...")

    def stop_live_feed(self):
        self.stop_event.set()
        if self.lidar_thread: self.lidar_thread.join(timeout=1)
        self.live_mode = False
        self.btn_live_toggle.config(text="Start Live Feed")
        self.set_csv_mode_ui(False) # Keep CSV controls disabled until file is loaded
        self.update_status("Live feed stopped. Open a CSV file to browse data.")
        
    def lidar_reader_thread(self, port):
        """Background thread to read from serial and put full scans into a queue."""
        try:
            ser = serial.Serial(port, 230400, timeout=1)
        except serial.SerialException as e:
            self.data_queue.put(("error", f"Could not open port {port}: {e}"))
            return
            
        current_scan = []
        last_angle = 0
        
        while not self.stop_event.is_set():
            packet = find_packet(ser)
            if packet:
                points, speed = parse_ld19_packet(packet)
                if points:
                    # Check for revolution completion (angle wraps around)
                    current_angle = points[0][0]
                    if current_angle < last_angle and current_scan:
                        df = pd.DataFrame(current_scan, columns=['angle', 'distance', 'confidence'])
                        df['timestamp'] = time.time()
                        self.data_queue.put(("data", df))
                        current_scan = []
                    
                    current_scan.extend(points)
                    last_angle = current_angle
        ser.close()

    def check_lidar_queue(self):
        """Check queue for new data from the LiDAR thread."""
        try:
            msg_type, data = self.data_queue.get_nowait()
            if msg_type == "error":
                messagebox.showerror("Live Feed Error", data)
                self.stop_live_feed()
                return
            
            # Add new data and update
            self.data_groups.append(data)
            if len(self.data_groups) > MAX_DATA_GROUPS_LIVE:
                self.data_groups.pop(0)
            
            new_max = data['distance'].max() * 1.1
            if new_max > self.max_dist: self.max_dist = new_max

            self.current_round_index = len(self.data_groups) - 1
            self.update_table(data)
            self.update_plot()
            self.update_status(f"Live Mode. Displaying scan {self.current_round_index + 1}. Points: {len(data)}")

        except queue.Empty:
            pass # No new data yet
        
        if self.live_mode:
            self.root.after(50, self.check_lidar_queue)

    def set_csv_mode_ui(self, enabled, running=False):
        """Enable/disable UI controls based on mode."""
        state = tk.NORMAL if enabled else tk.DISABLED
        self.btn_next.config(state=state)
        self.btn_prev.config(state=state)
        self.btn_run_stop.config(state=state)
        if running:
            self.btn_next.config(state=tk.DISABLED)
            self.btn_prev.config(state=tk.DISABLED)
            self.btn_open_csv.config(state=tk.DISABLED)
        else:
             self.btn_open_csv.config(state=tk.NORMAL)

    def reset_data(self):
        """Clears all stored scan data."""
        self.data_groups = []
        self.current_round_index = -1
        self.is_running = False
        self.setup_plot()
        self.canvas.draw()
        self.tree.delete(*self.tree.get_children())
    
    def reset_ui(self):
        """Resets the entire UI to its initial state."""
        self.reset_data()
        self.set_csv_mode_ui(False)
        self.root.title("LiDAR Data Visualizer")
        self.update_status("Ready. Open a CSV or start a live feed.")
        
    def update_status(self, text):
        self.status_var.set(text)

    def on_closing(self):
        """Handle window close event gracefully."""
        self.is_running = False
        if self.live_mode:
            self.stop_live_feed()
        self.root.destroy()
        
if __name__ == "__main__":
    root = tk.Tk()
    app = LidarGUI(root)
    root.mainloop()
