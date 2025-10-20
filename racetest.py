import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter1d

INPUT_FILE_NAME = "berlin.csv"  # Modify this to be your track!


def find_midline(
    left_x: np.ndarray,
    left_y: np.ndarray,
    right_x: np.ndarray,
    right_y: np.ndarray,
    num_midpoints: int = 1000
) -> tuple[np.ndarray, np.ndarray]:
    """Compute geometric midline of a track."""
    def parameterize_curve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dist = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
        cumdist = np.insert(np.cumsum(dist), 0, 0)
        return cumdist / cumdist[-1]

    t_left = parameterize_curve(left_x, left_y)
    t_right = parameterize_curve(right_x, right_y)
    t_uniform = np.linspace(0, 1, num_midpoints)

    left_x_interp = np.interp(t_uniform, t_left, left_x)
    left_y_interp = np.interp(t_uniform, t_left, left_y)
    right_x_interp = np.interp(t_uniform, t_right, right_x)
    right_y_interp = np.interp(t_uniform, t_right, right_y)

    mid_x = (left_x_interp + right_x_interp) / 2
    mid_y = (left_y_interp + right_y_interp) / 2

    return mid_x, mid_y


def generate_raceline(
    mid_x: np.ndarray,
    mid_y: np.ndarray,
    left_x: np.ndarray,
    left_y: np.ndarray,
    right_x: np.ndarray,
    right_y: np.ndarray,
    gain: float = 0.6,
    spline_smooth: float = 0.001,
    points: int = 1000,
    curv_smooth: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth raceline that cuts corners based on curvature."""
    tck, _ = splprep([mid_x, mid_y], s=spline_smooth)
    u_fine = np.linspace(0, 1, points)
    x_spline, y_spline = splev(u_fine, tck)

    dx, dy = splev(u_fine, tck, der=1)
    ddx, ddy = splev(u_fine, tck, der=2)

    curvature = (dx * ddy - dy * ddx) / np.power(dx**2 + dy**2, 1.5)
    curvature = gaussian_filter1d(curvature, sigma=curv_smooth)

    norm_x = -dy / np.sqrt(dx**2 + dy**2)
    norm_y = dx / np.sqrt(dx**2 + dy**2)

    left_x_interp = np.interp(u_fine, np.linspace(0, 1, len(left_x)), left_x)
    left_y_interp = np.interp(u_fine, np.linspace(0, 1, len(left_y)), left_y)
    right_x_interp = np.interp(u_fine, np.linspace(0, 1, len(right_x)), right_x)
    right_y_interp = np.interp(u_fine, np.linspace(0, 1, len(right_y)), right_y)
    track_width = np.sqrt((left_x_interp - right_x_interp)**2 + (left_y_interp - right_y_interp)**2)

    inside_dir = -np.sign(curvature)
    inside_dir = gaussian_filter1d(inside_dir, sigma=curv_smooth * 2)

    shift_amount = gain * track_width / 2
    race_x = x_spline + inside_dir * shift_amount * norm_x
    race_y = y_spline + inside_dir * shift_amount * norm_y

    return race_x, race_y


def save_line_to_csv(x: np.ndarray, y: np.ndarray, filename: str):
    """Save a line to CSV with columns x,y."""
    df = pd.DataFrame({'x': x, 'y': y})
    df.to_csv(filename, index=False)
    print(f"Saved {filename} with {len(x)} points.")


if __name__ == "__main__":
    df = pd.read_csv('./tracks/' + INPUT_FILE_NAME)
    left_df = df[df['type'] == 'left']
    right_df = df[df['type'] == 'right']

    left_x, left_y = left_df['x'].to_numpy(), left_df['y'].to_numpy()
    right_x, right_y = right_df['x'].to_numpy(), right_df['y'].to_numpy()

    mid_x, mid_y = find_midline(left_x, left_y, right_x, right_y)
    race_x, race_y = generate_raceline(mid_x, mid_y, left_x, left_y, right_x, right_y)

    # Save to CSV
    save_line_to_csv(mid_x, mid_y, 'midline.csv')
    save_line_to_csv(race_x, race_y, 'raceline.csv')

    # Plot
    plt.figure(figsize=(12, 7))
    plt.plot(left_x, left_y, color='blue', label='Left Boundary', marker='o', markersize=1)
    plt.plot(right_x, right_y, color='gold', label='Right Boundary', marker='o', markersize=1)
    plt.plot(mid_x, mid_y, color='green', linestyle='--', label='Geometric Midline')
    plt.plot(race_x, race_y, color='red', linewidth=2, label='Raceline')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.title("Track Boundaries, Midline, and Raceline")
    plt.show()
