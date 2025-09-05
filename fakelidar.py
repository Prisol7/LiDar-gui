import csv
import numpy as np
import time
import math

# --- Simulation Parameters ---
OUTPUT_FILE = 'fake_lidar_data.csv'
NUM_REVOLUTIONS = 100          # How many full 360-degree scans to generate
POINTS_PER_REVOLUTION = 360    # Number of data points in one scan
SCAN_RATE_HZ = 5.0             # How many scans per second (5Hz is common)
ROOM_SIZE = (10.0, 10.0)       # (width, height) of the simulated room in meters
LIDAR_POS = (ROOM_SIZE[0] / 2, ROOM_SIZE[1] / 2) # Place LiDAR in the center

# --- Simulated Objects ---
# Each object is a dictionary with its initial position and radius.
# They will move slightly over time.
INITIAL_OBJECTS = [
    {'pos': [2.0, 3.0], 'radius': 0.3, 'vel': [0.1, 0.05]}, # Moving object
    {'pos': [7.0, 8.0], 'radius': 0.5, 'vel': [0.0, 0.0]},  # Static object
    {'pos': [8.0, 2.0], 'radius': 0.25, 'vel': [0.0, 0.0]}, # Static object
]

# --- Noise Parameters ---
DISTANCE_NOISE_STD_DEV = 0.02  # Standard deviation for distance noise (2cm)
ANGLE_NOISE_STD_DEV = 0.1      # Standard deviation for angle noise (0.1 degrees)

def ray_circle_intersection(ray_origin, ray_direction, circle_center, circle_radius):
    """
    Calculates the intersection distance of a ray with a circle.
    Returns the distance or infinity if no intersection.
    """
    oc = ray_origin - circle_center
    a = np.dot(ray_direction, ray_direction)
    b = 2.0 * np.dot(oc, ray_direction)
    c = np.dot(oc, oc) - circle_radius**2
    discriminant = b**2 - 4*a*c
    if discriminant < 0:
        return float('inf')
    else:
        t1 = (-b - math.sqrt(discriminant)) / (2.0 * a)
        # t2 = (-b + math.sqrt(discriminant)) / (2.0 * a)
        if t1 >= 0:
            return t1
        return float('inf')


def get_simulated_distance(angle_rad, objects):
    """
    Casts a ray at a given angle and finds the distance to the first thing it hits
    (either a wall or an object).
    """
    ray_origin = np.array(LIDAR_POS)
    ray_direction = np.array([math.sin(angle_rad), math.cos(angle_rad)]) # Angle from North, clockwise

    min_dist = float('inf')

    # 1. Check for intersections with room walls
    # Check top wall (y = ROOM_SIZE[1])
    if ray_direction[1] > 0:
        t = (ROOM_SIZE[1] - ray_origin[1]) / ray_direction[1]
        x_intersect = ray_origin[0] + t * ray_direction[0]
        if 0 <= x_intersect <= ROOM_SIZE[0]:
            min_dist = min(min_dist, t)

    # Check bottom wall (y = 0)
    if ray_direction[1] < 0:
        t = (0 - ray_origin[1]) / ray_direction[1]
        x_intersect = ray_origin[0] + t * ray_direction[0]
        if 0 <= x_intersect <= ROOM_SIZE[0]:
            min_dist = min(min_dist, t)
            
    # Check right wall (x = ROOM_SIZE[0])
    if ray_direction[0] > 0:
        t = (ROOM_SIZE[0] - ray_origin[0]) / ray_direction[0]
        y_intersect = ray_origin[1] + t * ray_direction[1]
        if 0 <= y_intersect <= ROOM_SIZE[1]:
            min_dist = min(min_dist, t)

    # Check left wall (x = 0)
    if ray_direction[0] < 0:
        t = (0 - ray_origin[0]) / ray_direction[0]
        y_intersect = ray_origin[1] + t * ray_direction[1]
        if 0 <= y_intersect <= ROOM_SIZE[1]:
            min_dist = min(min_dist, t)

    # 2. Check for intersections with objects
    for obj in objects:
        dist = ray_circle_intersection(ray_origin, ray_direction, np.array(obj['pos']), obj['radius'])
        min_dist = min(min_dist, dist)

    return min_dist


def generate_data():
    """
    Main function to generate the fake data and write it to a CSV file.
    """
    print(f"Generating {NUM_REVOLUTIONS} scans of fake LiDAR data...")
    start_time = time.time()
    
    objects = [obj.copy() for obj in INITIAL_OBJECTS]

    with open(OUTPUT_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        
        for rev in range(NUM_REVOLUTIONS):
            timestamp = start_time + (rev / SCAN_RATE_HZ)
            
            # Update object positions for dynamic simulation
            for obj in objects:
                obj['pos'][0] += obj['vel'][0] / SCAN_RATE_HZ
                obj['pos'][1] += obj['vel'][1] / SCAN_RATE_HZ
                # Bounce off walls
                if not 0 < obj['pos'][0] < ROOM_SIZE[0]: obj['vel'][0] *= -1
                if not 0 < obj['pos'][1] < ROOM_SIZE[1]: obj['vel'][1] *= -1

            for i in range(POINTS_PER_REVOLUTION):
                angle_deg_clean = (i / POINTS_PER_REVOLUTION) * 360.0
                angle_deg_noisy = angle_deg_clean + np.random.normal(0, ANGLE_NOISE_STD_DEV)
                
                angle_rad = np.deg2rad(angle_deg_noisy)

                distance_clean = get_simulated_distance(angle_rad, objects)
                
                # Only add noise if we hit something
                if distance_clean != float('inf'):
                    distance_noisy = distance_clean + np.random.normal(0, DISTANCE_NOISE_STD_DEV)
                    # Confidence is higher for closer, less noisy points
                    confidence = max(10, int(95 - distance_clean * 5))
                    
                    writer.writerow([
                        f"{timestamp:.6f}",
                        f"{angle_deg_noisy:.4f}",
                        f"{max(0.01, distance_noisy):.4f}", # Ensure distance is positive
                        confidence
                    ])
            
            if (rev + 1) % 10 == 0:
                print(f"  ...completed scan {rev + 1}/{NUM_REVOLUTIONS}")

    print(f"\nSuccessfully generated fake LiDAR data in '{OUTPUT_FILE}'")


if __name__ == "__main__":
    generate_data()