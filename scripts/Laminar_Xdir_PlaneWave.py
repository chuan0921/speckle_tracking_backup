import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.signal import hilbert
import cv2
import warnings
import csv
import os
from datetime import datetime

# Enable interactive mode for real-time plotting
plt.ion()

# ==========================================================
# Rayleigh Distribution Verification Functions
# ==========================================================

def rayleigh_fit(data):
    """
    Estimate Rayleigh distribution parameter sigma from data

    Parameters:
    -----------
    data : array
        Data samples (should be positive values)

    Returns:
    --------
    sigma : float
        Estimated sigma parameter (sigma = sqrt(mean(data^2) / 2))
    """
    # Maximum likelihood estimator for Rayleigh sigma
    sigma = np.sqrt(np.mean(data**2) / 2)
    return sigma


def rayleigh_pdf(r, sigma):
    """
    Rayleigh probability density function

    Parameters:
    -----------
    r : array
        Values at which to evaluate PDF
    sigma : float
        Rayleigh distribution parameter

    Returns:
    --------
    pdf : array
        Probability density values
    """
    return (r / sigma**2) * np.exp(-r**2 / (2 * sigma**2))


def plot_rayleigh_comparison(data, title, save_path):
    """
    Plot histogram of data compared with fitted Rayleigh distribution

    Parameters:
    -----------
    data : array
        Data to analyze
    title : str
        Plot title
    save_path : str
        Path to save figure
    """
    # Remove any non-positive or NaN values
    data_clean = data[np.isfinite(data) & (data > 0)]

    # Estimate Rayleigh parameter
    sigma_est = rayleigh_fit(data_clean)

    # Create histogram
    fig = plt.figure(figsize=(10, 6))
    counts, bins, _ = plt.hist(data_clean, bins=50, density=True,
                                alpha=0.7, color='blue', edgecolor='black',
                                label='Actual Data')

    # Plot theoretical Rayleigh distribution
    r_theory = np.linspace(0, np.max(data_clean), 200)
    pdf_theory = rayleigh_pdf(r_theory, sigma_est)
    plt.plot(r_theory, pdf_theory, 'r-', linewidth=2.5,
             label=f'Rayleigh PDF (σ={sigma_est:.4f})')

    # Add statistics text
    mean_data = np.mean(data_clean)
    std_data = np.std(data_clean)
    mean_theory = sigma_est * np.sqrt(np.pi / 2)
    std_theory = sigma_est * np.sqrt((4 - np.pi) / 2)

    stats_text = f'Data: Mean={mean_data:.4f}, Std={std_data:.4f}\n'
    stats_text += f'Theory: Mean={mean_theory:.4f}, Std={std_theory:.4f}'

    plt.text(0.98, 0.97, stats_text, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.xlabel('Amplitude', fontsize=12)
    plt.ylabel('Probability Density', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='upper right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=150)
    print(f'Saved Rayleigh verification: {save_path}')
    plt.close(fig)


# ==========================================================
# Helper Functions for Speckle Tracking
# ==========================================================

def extract_roi(image, center_x, center_z, roi_size, x_grid, z_grid):
    """
    Extract ROI from image at specified center position

    Parameters:
    -----------
    image : 2D array
        The B-mode image (envelope)
    center_x : float
        X coordinate of ROI center (mm)
    center_z : float
        Z coordinate of ROI center (mm)
    roi_size : float
        Size of ROI (mm), square ROI
    x_grid : 1D array
        X axis grid values
    z_grid : 1D array
        Z axis grid values

    Returns:
    --------
    roi : 2D array
        Extracted ROI region
    indices : tuple
        (z_min_idx, z_max_idx, x_min_idx, x_max_idx)
    """
    half_size = roi_size / 2

    # Find indices corresponding to ROI boundaries
    x_min_idx = np.argmin(np.abs(x_grid - (center_x - half_size)))
    x_max_idx = np.argmin(np.abs(x_grid - (center_x + half_size)))
    z_min_idx = np.argmin(np.abs(z_grid - (center_z - half_size)))
    z_max_idx = np.argmin(np.abs(z_grid - (center_z + half_size)))

    roi = image[z_min_idx:z_max_idx+1, x_min_idx:x_max_idx+1]

    return roi, (z_min_idx, z_max_idx, x_min_idx, x_max_idx)


def compute_ncc(template, search_region):
    """
    Compute normalized cross-correlation between template and search region

    Parameters:
    -----------
    template : 2D array
        Template image (ROI from reference frame)
    search_region : 2D array
        Search region from current frame

    Returns:
    --------
    ncc_value : float
        Normalized cross-correlation coefficient (-1 to 1)
    """
    # Normalize both images
    template_norm = (template - np.mean(template)) / (np.std(template) + 1e-10)
    search_norm = (search_region - np.mean(search_region)) / (np.std(search_region) + 1e-10)

    # Compute NCC
    ncc_value = np.mean(template_norm * search_norm)

    return ncc_value


def ncc_search(template, search_image, search_center_x, search_center_z,
               search_window_size, x_grid, z_grid):
    """
    Search for best match of template in search window using NCC

    Parameters:
    -----------
    template : 2D array
        Template ROI from reference frame
    search_image : 2D array
        Image to search in
    search_center_x : float
        X coordinate of search window center (mm)
    search_center_z : float
        Z coordinate of search window center (mm)
    search_window_size : float
        Size of search window (mm)
    x_grid : 1D array
        X axis grid values
    z_grid : 1D array
        Z axis grid values

    Returns:
    --------
    best_ncc : float
        Maximum NCC value found
    best_x : float
        X coordinate of best match (mm)
    best_z : float
        Z coordinate of best match (mm)
    """
    template_h, template_w = template.shape
    half_window = search_window_size / 2

    # Get search window boundaries
    x_min_idx = np.argmin(np.abs(x_grid - (search_center_x - half_window)))
    x_max_idx = np.argmin(np.abs(x_grid - (search_center_x + half_window)))
    z_min_idx = np.argmin(np.abs(z_grid - (search_center_z - half_window)))
    z_max_idx = np.argmin(np.abs(z_grid - (search_center_z + half_window)))

    # Initialize
    best_ncc = -1
    best_x = search_center_x
    best_z = search_center_z

    # Slide template through search window
    for z_idx in range(z_min_idx, z_max_idx - template_h + 1):
        for x_idx in range(x_min_idx, x_max_idx - template_w + 1):
            # Extract candidate region
            candidate = search_image[z_idx:z_idx+template_h, x_idx:x_idx+template_w]

            # Check if candidate has same size as template
            if candidate.shape != template.shape:
                continue

            # Compute NCC
            ncc_val = compute_ncc(template, candidate)

            # Update best match
            if ncc_val > best_ncc:
                best_ncc = ncc_val
                # Calculate center position of this candidate
                best_z = z_grid[z_idx + template_h // 2]
                best_x = x_grid[x_idx + template_w // 2]

    return best_ncc, best_x, best_z


# ==========================================================
# Plane Wave Functions
# ==========================================================

def calculate_plane_wave_delays(element_centers, angle_deg, c):
    """
    Calculate transmit delays for plane wave at specified angle

    Parameters:
    -----------
    element_centers : array (N_elements, 3)
        Element center positions [x, y, z]
    angle_deg : float
        Steering angle in degrees (0 = perpendicular to array)
    c : float
        Speed of sound (m/s)

    Returns:
    --------
    delays : array (N_elements,)
        Transmit delay for each element (seconds)
    """
    angle_rad = np.deg2rad(angle_deg)

    # Get x positions of elements
    x_positions = element_centers[:, 0]

    # Reference position (center of array)
    x_ref = np.mean(x_positions)

    # Calculate delays: delay = (x - x_ref) * sin(angle) / c
    delays = (x_positions - x_ref) * np.sin(angle_rad) / c

    # Make all delays positive by adding offset
    delays = delays - np.min(delays)

    return delays


def generate_plane_wave_image(x_scatter, y_scatter, z_scatter, amplitudes,
                              element_centers, element_indices, angle_deg, X, Z, fx, c,
                              sigma_x, sigma_z, sigma_y, p_comp):
    """
    Generate ultrasound image using plane wave transmission and dynamic receive focusing

    Parameters:
    -----------
    x_scatter, y_scatter, z_scatter : arrays
        Scatterer positions
    amplitudes : array
        Scatterer amplitudes
    element_centers : array (N_elements, 3)
        All element positions
    element_indices : array
        Indices of elements to use (e.g., [0] or [1])
    angle_deg : float
        Plane wave steering angle (degrees)
    X, Z : 2D arrays
        Image grid coordinates
    fx : float
        Center frequency (Hz)
    c : float
        Speed of sound (m/s)
    sigma_x, sigma_z, sigma_y : float
        PSF widths
    p_comp : float
        Directivity compensation parameter

    Returns:
    --------
    composite_image : 2D array
        RF image data
    """
    # Select only specified elements
    selected_centers = element_centers[element_indices]
    N_selected = len(element_indices)
    num_scatterers = len(x_scatter)

    # Calculate transmit delays for plane wave (only for selected elements)
    tx_delays = calculate_plane_wave_delays(selected_centers, angle_deg, c)

    # Initialize image
    composite_image = np.zeros(X.shape, dtype=complex)

    # For each image point, perform dynamic receive focusing
    print(f'  Generating plane wave image using elements {element_indices} at angle {angle_deg:.1f}°...')

    # Create element-wise images first (for all scatterers)
    element_images = []

    for idx in range(N_selected):
        elem_image = np.zeros(X.shape, dtype=complex)
        elem_pos = selected_centers[idx]
        tx_delay_elem = tx_delays[idx]

        # Add contribution from all scatterers
        for s in range(num_scatterers):
            # Transmit time: plane wave delay + propagation from wavefront to scatterer
            # For plane wave, we need to calculate when the wavefront reaches the scatterer
            angle_rad = np.deg2rad(angle_deg)

            # Distance from element to scatterer
            r_tx = np.sqrt((x_scatter[s] - elem_pos[0])**2 +
                          (y_scatter[s] - elem_pos[1])**2 +
                          (z_scatter[s] - elem_pos[2])**2)

            # Plane wave propagation time to scatterer
            tx_time = tx_delay_elem + r_tx / c

            # Receive: distance from scatterer to each imaging point
            r_rx = np.sqrt((X - x_scatter[s])**2 +
                          (Z - z_scatter[s])**2 +
                          (y_scatter[s])**2)
            rx_time = r_rx / c

            # Total time
            total_time = tx_time + rx_time

            # Calculate directivity (simplified)
            r_vec = np.array([x_scatter[s] - elem_pos[0],
                             y_scatter[s] - elem_pos[1],
                             z_scatter[s] - elem_pos[2]])
            r_norm = np.linalg.norm(r_vec)
            if r_norm > 0:
                directivity = (r_vec[2] / r_norm) ** (2 * (1 - p_comp))
            else:
                directivity = 0

            # Elevational weight
            elev_weight = np.exp(-(y_scatter[s]**2) / (2 * sigma_y**2))

            # Phase
            phase = 2 * np.pi * fx * total_time

            # PSF (spatial weighting)
            psf_weight = np.exp(-(((X - x_scatter[s])**2)/(2*sigma_x**2) +
                                 ((Z - z_scatter[s])**2)/(2*sigma_z**2)))

            # Add to element image (complex signal)
            elem_image += (amplitudes[s] * directivity * elev_weight *
                          psf_weight * np.exp(1j * phase))

        element_images.append(elem_image)

    # Delay-and-sum beamforming for each pixel
    print(f'  Applying delay-and-sum beamforming...')
    composite_image = np.sum(element_images, axis=0)

    # Take real part for RF signal
    composite_image = np.real(composite_image)

    return composite_image


def visualize_plane_wave(element_centers, angles, c, results_dir):
    """
    Visualize plane wave transmission patterns

    Parameters:
    -----------
    element_centers : array
        Element positions
    angles : list
        List of steering angles
    c : float
        Speed of sound
    results_dir : str
        Directory to save figures
    """
    fig, axes = plt.subplots(1, len(angles), figsize=(6*len(angles), 5))
    if len(angles) == 1:
        axes = [axes]

    for idx, angle in enumerate(angles):
        ax = axes[idx]

        # Calculate delays
        delays = calculate_plane_wave_delays(element_centers, angle, c)

        # Plot element positions
        x_elem = element_centers[:, 0] * 1e3  # Convert to mm

        # Plot delays
        ax.stem(x_elem, delays * 1e6, basefmt=' ')  # Convert to microseconds
        ax.set_xlabel('Element X Position (mm)')
        ax.set_ylabel('Transmit Delay (μs)')
        ax.set_title(f'Plane Wave Delay Pattern\nAngle = {angle:.1f}°')
        ax.grid(True, alpha=0.3)

        # Add wavefront illustration
        ax2 = ax.twinx()
        z_wave = np.linspace(0, 30, 100)  # mm
        angle_rad = np.deg2rad(angle)

        for x_pos in x_elem:
            delay_time = delays[np.argmin(np.abs(element_centers[:, 0]*1e3 - x_pos))]
            x_wave = x_pos + z_wave * np.tan(angle_rad) - delay_time * c * 1e3
            ax2.plot(x_wave, z_wave, 'r-', alpha=0.3, linewidth=0.5)

        ax2.set_ylabel('Propagation Distance (mm)', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        ax2.set_ylim([30, 0])

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'delay_pattern.png'), dpi=150)
    print(f'Saved: delay_pattern.png')


# ==========================================================
# Main Simulation Parameters
# ==========================================================

# Define simulation parameters
fx = 5e6  # Center frequency: 5 MHz
c = 1540  # Speed of sound in tissue (m/s)
wavelength = c / fx
gap = 0.01e-3
N_elements = 4  # Upgraded to 4 elements for 2D velocity measurement

# Plane wave angles (degrees)
PLANE_WAVE_ANGLES = [-15, 0, 15]

print(f'\n==========================================================')
print(f'PLANE WAVE ULTRASOUND IMAGING SIMULATION')
print(f'==========================================================')
print(f'Transmission Mode: Multi-Angle Plane Wave')
print(f'Steering Angles: {PLANE_WAVE_ANGLES}')
print(f'Receive Mode: Dynamic Focusing (Delay-and-Sum)')
print(f'Number of Elements: {N_elements}')
print(f'==========================================================\n')

# ------------------------------
# Element geometry definition (4 elements)
# ------------------------------
# Element parameters
elem_width = 0.3e-3   # 300 μm
elem_height = 6e-3    # 6 mm

# 4-element configuration:
# Left side (y=-1.505mm): Element 0 (x=-0.155mm) and Element 1 (x=-3.155mm)
# Right side (y=+1.505mm): Element 2 (x=-0.155mm) and Element 3 (x=-3.155mm)
data = np.array([
    # Element 0 (Left-1): x=-0.155mm, y=-1.505mm - Reference frame
    [1, -0.155e-3-elem_width/2, -1.505e-3+elem_height/2, 0,
        -0.155e-3-elem_width/2, -1.505e-3-elem_height/2, 0,
        -0.155e-3+elem_width/2, -1.505e-3-elem_height/2, 0,
        -0.155e-3+elem_width/2, -1.505e-3+elem_height/2, 0,
        1, elem_width, elem_height, 0, 0, 0],

    # Element 1 (Left-2): x=-3.155mm, y=-1.505mm - Moving frame
    [2, -3.155e-3-elem_width/2, -1.505e-3+elem_height/2, 0,
        -3.155e-3-elem_width/2, -1.505e-3-elem_height/2, 0,
        -3.155e-3+elem_width/2, -1.505e-3-elem_height/2, 0,
        -3.155e-3+elem_width/2, -1.505e-3+elem_height/2, 0,
        1, elem_width, elem_height, 0, 0, 0],

    # Element 2 (Right-1): x=-0.155mm, y=+1.505mm - For future y-velocity
    [3, -0.155e-3-elem_width/2, 1.505e-3+elem_height/2, 0,
        -0.155e-3-elem_width/2, 1.505e-3-elem_height/2, 0,
        -0.155e-3+elem_width/2, 1.505e-3-elem_height/2, 0,
        -0.155e-3+elem_width/2, 1.505e-3+elem_height/2, 0,
        1, elem_width, elem_height, 0, 0, 0],

    # Element 3 (Right-2): x=-3.155mm, y=+1.505mm - For future y-velocity
    [4, -3.155e-3-elem_width/2, 1.505e-3+elem_height/2, 0,
        -3.155e-3-elem_width/2, 1.505e-3-elem_height/2, 0,
        -3.155e-3+elem_width/2, 1.505e-3-elem_height/2, 0,
        -3.155e-3+elem_width/2, 1.505e-3+elem_height/2, 0,
        1, elem_width, elem_height, 0, 0, 0]
])

# Calculate element centers (x, y, z) using four corners averaged
element_centers = np.zeros((N_elements, 3))
for i in range(N_elements):
    x_coords = [data[i, 1], data[i, 4], data[i, 7], data[i, 10]]
    y_coords = [data[i, 2], data[i, 5], data[i, 8], data[i, 11]]
    z_coords = [data[i, 3], data[i, 6], data[i, 9], data[i, 12]]
    element_centers[i, :] = [np.mean(x_coords), np.mean(y_coords), np.mean(z_coords)]

# Define element groups for different measurement modes
# For xz velocity measurement: use left-side elements (same y plane)
odd_idx = np.array([0])   # Element 0 (Left-1) for reference frame
even_idx = np.array([1])  # Element 1 (Left-2) for moving frame

# Note: For future y-velocity measurement, change to:
# odd_idx = np.array([0])   # Element 0 (Left-1)
# even_idx = np.array([2])  # Element 2 (Right-1)

print('\n==========================================================')
print('Element Configuration')
print('==========================================================')
print('All element centers:')
for i in range(N_elements):
    print(f'  Element {i}: x={element_centers[i, 0]*1e3:.4f}mm, '
          f'y={element_centers[i, 1]*1e3:.4f}mm, z={element_centers[i, 2]*1e3:.4f}mm')

print(f'\nCurrent measurement mode: xz velocity')
print(f'Reference frame element(s): {odd_idx} (Element 0)')
print(f'Moving frame element(s): {even_idx} (Element 1)')

# Calculate separation between reference and moving elements
ref_pos = element_centers[odd_idx[0]]
mov_pos = element_centers[even_idx[0]]
dx = abs(ref_pos[0] - mov_pos[0]) * 1e3
dy = abs(ref_pos[1] - mov_pos[1]) * 1e3
dz = abs(ref_pos[2] - mov_pos[2]) * 1e3

print(f'\nElement separation:')
print(f'  Δx = {dx:.4f} mm (lateral)')
print(f'  Δy = {dy:.4f} mm (elevational)')
print(f'  Δz = {dz:.4f} mm (axial)')
print(f'  Same y-plane: {dy < 0.001} (good for high NCC)')
print('==========================================================')

# ------------------------------
# Grid definition
# ------------------------------
x_size = 10
z_size = 13
dx = 0.02
x = np.arange(-x_size/2, x_size/2 + dx, dx)
z = np.arange(0, z_size + dx, dx)
X, Z = np.meshgrid(x, z)

# ------------------------------
# Vessel and ROI parameters
# ------------------------------
vessel_cx = 0
vessel_cz = z_size / 2

# ROI parameters for speckle tracking
speckle_size = wavelength * 1e3  # Convert to mm, approximately 0.3mm
num_rois = 10
roi_size = 1.5  # mm, to contain at least 10 speckles
search_window_size = roi_size * 2  # 3mm, 2x ROI size

# Create 10 ROIs uniformly distributed across vessel diameter
roi_x_positions = np.linspace(-5, 5, num_rois)
roi_z_position = vessel_cz  # All ROIs at vessel center in z direction

print(f'\n==========================================================')
print(f'ROI Configuration for Speckle Tracking')
print(f'==========================================================')
print(f'Number of ROIs: {num_rois}')
print(f'ROI Size: {roi_size:.2f} mm x {roi_size:.2f} mm')
print(f'Speckle Size (wavelength): {speckle_size:.3f} mm')
print(f'Speckles per ROI: ~{(roi_size/speckle_size)**2:.1f}')
print(f'Search Window Size: {search_window_size:.2f} mm x {search_window_size:.2f} mm')
print(f'ROI X Positions (mm): {roi_x_positions}')
print(f'==========================================================\n')

# ------------------------------
# Simulation parameters
# ------------------------------
num_scatterers = 3000
y_size = 5
sigma_y = 0.3
p_comp = 1
R = 5
Vmax = 10
dt = 1 / 100
num_frames = 50
num_iterations = 1

# Storage arrays for multi-ROI tracking
all_roi_ncc = np.zeros((num_rois, num_frames))
all_roi_displacement_x = np.zeros((num_rois, num_frames))
all_roi_displacement_z = np.zeros((num_rois, num_frames))
all_roi_velocity_x = np.zeros(num_rois)

# Create results directory with timestamp
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
results_dir = os.path.join('..', 'results', f'planewave_{timestamp}')
if not os.path.exists(results_dir):
    os.makedirs(results_dir)
    print(f'Created results directory: {results_dir}/')
else:
    print(f'Using existing results directory: {results_dir}/')

# Visualize plane wave delay patterns
print('\n==========================================================')
print('Generating Plane Wave Verification Figures')
print('==========================================================')
visualize_plane_wave(element_centers, PLANE_WAVE_ANGLES, c, results_dir)

# ==========================================================
# Main loop for iterations
# ==========================================================
for iter_idx in range(num_iterations):
    print(f'\n=============================================')
    print(f'Starting Iteration {iter_idx+1}/{num_iterations}')
    print(f'=============================================')

    # Generate scatterers
    x_scatter = x_size * np.random.rand(num_scatterers) - x_size/2
    z_scatter = z_size * np.random.rand(num_scatterers)
    y_scatter = y_size * np.random.rand(num_scatterers) - y_size/2
    amplitudes = np.random.randn(num_scatterers) * (1 + 0.5*np.random.rand(num_scatterers))

    # Calculate velocity profile (laminar flow)
    r = np.sqrt((x_scatter - vessel_cx)**2 + (z_scatter - vessel_cz)**2)
    v_profile = Vmax * (1 - (r / R)**2)
    v_profile[r > R] = 0
    x_move_speed = v_profile * dt  # Movement in X direction (mm)

    # Rayleigh distribution verification - Scatterer amplitudes (first iteration only)
    if iter_idx == 0:
        print('\n==========================================================')
        print('Rayleigh Distribution Verification - Scatterer Amplitudes')
        print('==========================================================')
        plot_rayleigh_comparison(
            np.abs(amplitudes),
            'Scatterer Amplitude Distribution vs Rayleigh (Plane Wave)',
            os.path.join(results_dir, 'rayleigh_amplitudes.png')
        )

    # Generate reference image using plane wave compound imaging
    print(f'\nGenerating reference frame using element(s) {odd_idx} (multi-angle compound)...')
    angle_images = []

    for angle in PLANE_WAVE_ANGLES:
        angle_img = generate_plane_wave_image(
            x_scatter, y_scatter, z_scatter, amplitudes,
            element_centers, odd_idx, angle, X, Z, fx, c,
            sigma_x=0.3, sigma_z=0.3, sigma_y=sigma_y, p_comp=p_comp
        )
        angle_images.append(angle_img)

    # Compound images (coherent averaging)
    composite_image_ref = np.mean(angle_images, axis=0)

    # Apply Hilbert transform to get envelope
    env_ref = np.abs(hilbert(composite_image_ref, axis=0))
    env_norm_ref = env_ref / np.max(env_ref)
    ref_image = np.maximum(20*np.log10(env_norm_ref + 1e-10), -30)

    # Rayleigh distribution verification - Image envelope (first iteration only)
    if iter_idx == 0:
        print('\n==========================================================')
        print('Rayleigh Distribution Verification - Image Envelope')
        print('==========================================================')
        plot_rayleigh_comparison(
            env_norm_ref.flatten(),
            'Image Envelope Distribution vs Rayleigh (Plane Wave)',
            os.path.join(results_dir, 'rayleigh_envelope.png')
        )

    # Extract reference ROIs from frame 1
    roi_templates = []
    roi_indices_list = []

    print(f'\nExtracting {num_rois} ROI templates from reference frame...')
    for roi_idx in range(num_rois):
        roi_x = roi_x_positions[roi_idx]
        roi_z = roi_z_position

        roi_template, roi_indices = extract_roi(env_norm_ref, roi_x, roi_z,
                                                roi_size, x, z)
        roi_templates.append(roi_template)
        roi_indices_list.append(roi_indices)

        print(f'  ROI {roi_idx+1}: x={roi_x:.2f}mm, z={roi_z:.2f}mm, size={roi_template.shape}')

    print(f'All ROI templates extracted successfully.\n')

    # Visualize multi-angle images
    if iter_idx == 0:
        fig_angles = plt.figure(figsize=(15, 4), num='Multi-Angle Plane Wave Images')

        for idx, angle in enumerate(PLANE_WAVE_ANGLES):
            plt.subplot(1, len(PLANE_WAVE_ANGLES)+1, idx+1)

            # Get envelope of angle image
            env_angle = np.abs(hilbert(angle_images[idx], axis=0))
            env_angle_norm = env_angle / np.max(env_angle)
            angle_image_db = np.maximum(20*np.log10(env_angle_norm + 1e-10), -30)

            plt.imshow(angle_image_db, extent=[x[0], x[-1], z[-1], z[0]],
                      cmap='gray', aspect='auto', vmin=-30, vmax=0)
            plt.xlabel('X (mm)')
            plt.ylabel('Z (mm)')
            plt.title(f'Angle = {angle}°')

            # Draw vessel
            vessel_circle = plt.Circle((vessel_cx, vessel_cz), R,
                                      fill=False, edgecolor='r', linewidth=1.5)
            plt.gca().add_patch(vessel_circle)

        # Show compound image
        plt.subplot(1, len(PLANE_WAVE_ANGLES)+1, len(PLANE_WAVE_ANGLES)+1)
        plt.imshow(ref_image, extent=[x[0], x[-1], z[-1], z[0]],
                  cmap='gray', aspect='auto', vmin=-30, vmax=0)
        plt.xlabel('X (mm)')
        plt.ylabel('Z (mm)')
        plt.title('Compound Image')
        plt.colorbar(label='dB')

        vessel_circle = plt.Circle((vessel_cx, vessel_cz), R,
                                  fill=False, edgecolor='r', linewidth=1.5)
        plt.gca().add_patch(vessel_circle)

        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'multi_angle_images.png'), dpi=150)
        print(f'Saved: multi_angle_images.png')

    # Initialize video writer
    if iter_idx == 0:
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        video = cv2.VideoWriter(os.path.join(results_dir, 'speckle_tracking_animation.avi'),
                               fourcc, 10.0, (800, 600))
        fig_frames = plt.figure(figsize=(12, 8), num='Speckle Tracking - Multi-ROI (Plane Wave)')

    # Frame loop
    for frame in range(num_frames):
        # Update scatterer positions in X direction
        x_scatter = x_scatter + x_move_speed

        # Generate plane wave compound image for current frame
        angle_images_frame = []

        for angle in PLANE_WAVE_ANGLES:
            angle_img_frame = generate_plane_wave_image(
                x_scatter, y_scatter, z_scatter, amplitudes,
                element_centers, even_idx, angle, X, Z, fx, c,
                sigma_x=0.3, sigma_z=0.3, sigma_y=sigma_y, p_comp=p_comp
            )
            angle_images_frame.append(angle_img_frame)

        # Compound images
        composite_image_frame = np.mean(angle_images_frame, axis=0)

        # Apply Hilbert transform to get envelope
        env_frame = np.abs(hilbert(composite_image_frame, axis=0))
        env_norm_frame = env_frame / np.max(env_frame)
        frame_image = np.maximum(20*np.log10(env_norm_frame + 1e-10), -30)

        # ===== Speckle Tracking: Search for each ROI in current frame =====
        for roi_idx in range(num_rois):
            roi_template = roi_templates[roi_idx]
            roi_x = roi_x_positions[roi_idx]
            roi_z = roi_z_position

            # Perform NCC search in search window
            best_ncc, best_x, best_z = ncc_search(roi_template, env_norm_frame,
                                                   roi_x, roi_z,
                                                   search_window_size, x, z)

            # Calculate displacement relative to frame 1
            disp_x = best_x - roi_x
            disp_z = best_z - roi_z

            # Store results
            all_roi_ncc[roi_idx, frame] = best_ncc
            all_roi_displacement_x[roi_idx, frame] = disp_x
            all_roi_displacement_z[roi_idx, frame] = disp_z

        if iter_idx == 0:
            # Print progress
            print(f'  Frame {frame+1:02d}/{num_frames}:', end='')
            for roi_idx in [0, num_rois//2, num_rois-1]:
                ncc_val = all_roi_ncc[roi_idx, frame]
                dx = all_roi_displacement_x[roi_idx, frame]
                print(f' ROI{roi_idx+1}(NCC={ncc_val:.3f}, dx={dx:.3f}mm)', end='')
            print()

        # Generate video frame
        if iter_idx == 0:
            plt.figure(fig_frames.number)
            plt.clf()
            plt.imshow(frame_image, extent=[x[0], x[-1], z[-1], z[0]],
                      cmap='gray', aspect='auto')
            plt.colorbar(label='Intensity (dB)')
            plt.xlabel('Lateral Distance (mm)')
            plt.ylabel('Axial Distance (mm)')

            # Calculate average NCC
            avg_ncc = np.mean(all_roi_ncc[:, frame])
            plt.title(f'Frame {frame+1}/{num_frames}: Plane Wave Multi-ROI Tracking (Avg NCC = {avg_ncc:.3f})')

            # Draw vessel circle
            vessel_circle = plt.Circle((vessel_cx, vessel_cz), R,
                                      fill=False, edgecolor='r', linewidth=2, label='Vessel')
            plt.gca().add_patch(vessel_circle)

            # Draw all ROI positions
            for roi_idx in range(num_rois):
                roi_x_ref = roi_x_positions[roi_idx]
                roi_z_ref = roi_z_position
                half_roi = roi_size / 2

                # Reference ROI (green dashed)
                roi_rect_ref = plt.Rectangle((roi_x_ref - half_roi, roi_z_ref - half_roi),
                                            roi_size, roi_size,
                                            fill=False, edgecolor='lime', linewidth=1,
                                            linestyle='--', alpha=0.6)
                plt.gca().add_patch(roi_rect_ref)

                # Tracked ROI (yellow solid)
                tracked_x = roi_x_ref + all_roi_displacement_x[roi_idx, frame]
                tracked_z = roi_z_ref + all_roi_displacement_z[roi_idx, frame]
                roi_rect_tracked = plt.Rectangle((tracked_x - half_roi, tracked_z - half_roi),
                                                roi_size, roi_size,
                                                fill=False, edgecolor='yellow', linewidth=1.5)
                plt.gca().add_patch(roi_rect_tracked)

                # Displacement arrow
                if np.abs(all_roi_displacement_x[roi_idx, frame]) > 0.01:
                    plt.arrow(roi_x_ref, roi_z_ref,
                             all_roi_displacement_x[roi_idx, frame],
                             all_roi_displacement_z[roi_idx, frame],
                             head_width=0.15, head_length=0.1,
                             fc='cyan', ec='cyan', alpha=0.8, linewidth=1)

                # Label ROI number
                plt.text(roi_x_ref, roi_z_ref - 0.8, f'{roi_idx+1}',
                        color='white', fontsize=8, ha='center',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor='none', edgecolor='r', label='Vessel'),
                             Patch(facecolor='none', edgecolor='lime', linestyle='--', label='Reference ROI'),
                             Patch(facecolor='none', edgecolor='yellow', label='Tracked ROI')]
            plt.legend(handles=legend_elements, loc='upper right', fontsize=8)

            plt.tight_layout()

            # Convert to video frame
            fig_frames.canvas.draw()
            buffer_rgb = np.frombuffer(fig_frames.canvas.tostring_rgb(), dtype=np.uint8)
            width, height = fig_frames.canvas.get_width_height()

            total_pixels = len(buffer_rgb) // 3
            expected_pixels = width * height

            if total_pixels != expected_pixels:
                aspect_ratio = width / height
                actual_width = int(np.sqrt(total_pixels * aspect_ratio))
                actual_height = total_pixels // actual_width
                img = buffer_rgb.reshape((actual_height, actual_width, 3))
            else:
                img = buffer_rgb.reshape((height, width, 3))

            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, (800, 600))
            video.write(img)

            plt.pause(0.01)

    # ==========================================================
    # Calculate Velocities from Multi-ROI Tracking Results
    # ==========================================================
    print('\n======================================================')
    print('Calculating Velocities from ROI Tracking')
    print('======================================================')

    for roi_idx in range(num_rois):
        # Get final displacement at last frame
        final_disp_x = all_roi_displacement_x[roi_idx, -1]
        final_time = (num_frames - 1) * dt

        # Calculate x-direction velocity (mm/s)
        velocity_x = final_disp_x / final_time
        all_roi_velocity_x[roi_idx] = velocity_x

        # Calculate theoretical velocity
        roi_x_pos = roi_x_positions[roi_idx]
        r_pos = np.abs(roi_x_pos)
        if r_pos <= R:
            theoretical_vel = Vmax * (1 - (r_pos / R)**2)
        else:
            theoretical_vel = 0

        print(f'  ROI {roi_idx+1} (x={roi_x_pos:+.2f}mm):  '
              f'Measured Vx = {velocity_x:.3f} mm/s, '
              f'Theoretical = {theoretical_vel:.3f} mm/s, '
              f'Error = {abs(velocity_x - theoretical_vel):.3f} mm/s')

    print('======================================================\n')

    print(f'Completed Iteration {iter_idx+1}/{num_iterations}.\n')

# End of main iteration loop

# ==========================================================
# Final Analysis and Visualization
# ==========================================================
if 'video' in locals():
    video.release()

print('\n======================================================')
print('Multi-ROI Speckle Tracking - Final Results')
print('======================================================')

# Calculate statistics
center_roi_idx = num_rois // 2
measured_center_velocity = all_roi_velocity_x[center_roi_idx]
mean_measured_velocity = np.mean(all_roi_velocity_x)
std_measured_velocity = np.std(all_roi_velocity_x)

print(f'\n--- Velocity Statistics ---')
print(f'  Center ROI Velocity: {measured_center_velocity:.3f} mm/s')
print(f'  Mean Velocity (all ROIs): {mean_measured_velocity:.3f} mm/s')
print(f'  Std Velocity: {std_measured_velocity:.3f} mm/s')
print(f'  Theoretical Center Velocity (Vmax): {Vmax:.2f} mm/s')
print(f'  Error at Center: {abs(measured_center_velocity - Vmax) / Vmax * 100:.2f}%')
print('======================================================\n')

# ==========================================================
# Visualization 1: NCC Curves for Each ROI
# ==========================================================
fig_ncc = plt.figure(figsize=(14, 8), num='NCC Curves for All ROIs')

colors = plt.cm.jet(np.linspace(0, 1, num_rois))

for roi_idx in range(num_rois):
    plt.plot(np.arange(1, num_frames+1), all_roi_ncc[roi_idx, :],
             '-o', color=colors[roi_idx], linewidth=2, markersize=4,
             label=f'ROI {roi_idx+1} (x={roi_x_positions[roi_idx]:.1f}mm)')

plt.grid(True, alpha=0.3)
plt.xlabel('Frame Number', fontsize=12)
plt.ylabel('NCC Value', fontsize=12)
plt.title('Normalized Cross-Correlation for All ROIs vs Frame Number (Plane Wave)', fontsize=14)
plt.legend(loc='best', ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'ncc_curves_all_rois.png'), dpi=150)

# ==========================================================
# Visualization 2: Velocity Profile Comparison
# ==========================================================
fig_velocity = plt.figure(figsize=(12, 8), num='Velocity Profile Comparison')

# Calculate theoretical velocities
theoretical_velocities = np.zeros(num_rois)
for roi_idx in range(num_rois):
    r_pos = np.abs(roi_x_positions[roi_idx])
    if r_pos <= R:
        theoretical_velocities[roi_idx] = Vmax * (1 - (r_pos / R)**2)
    else:
        theoretical_velocities[roi_idx] = 0

# Plot comparison
plt.plot(roi_x_positions, theoretical_velocities, 'k-', linewidth=3,
         marker='s', markersize=8, label='Theoretical Profile')
plt.plot(roi_x_positions, all_roi_velocity_x, 'r-', linewidth=2.5,
         marker='o', markersize=8, label='Measured Profile (Plane Wave)')

# Mark vessel boundaries
plt.axvline(-R, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Vessel Boundary')
plt.axvline(R, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
plt.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)

# Error bars
velocity_errors = np.abs(all_roi_velocity_x - theoretical_velocities)
for roi_idx in range(num_rois):
    plt.plot([roi_x_positions[roi_idx], roi_x_positions[roi_idx]],
             [theoretical_velocities[roi_idx], all_roi_velocity_x[roi_idx]],
             'b--', alpha=0.5, linewidth=1)

plt.grid(True, alpha=0.3)
plt.xlabel('X Position (mm)', fontsize=12)
plt.ylabel('X-direction Velocity (mm/s)', fontsize=12)
plt.title(f'Blood Flow Velocity Profile - Plane Wave (Vmax={Vmax:.1f} mm/s, R={R:.1f} mm)', fontsize=14)
plt.legend(loc='upper right', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'velocity_profile_comparison.png'), dpi=150)

# ==========================================================
# Visualization 3: ROI Layout
# ==========================================================
fig_roi_layout = plt.figure(figsize=(10, 7.5), num='ROI Layout Visualization')
plt.imshow(ref_image, extent=[x[0], x[-1], z[-1], z[0]],
          cmap='gray', aspect='auto')
plt.colorbar(label='Intensity (dB)')
plt.xlabel('Lateral Distance (mm)')
plt.ylabel('Axial Distance (mm)')
plt.title('Multi-ROI Layout for Speckle Tracking (Plane Wave)')

# Vessel boundary
vessel_circle = plt.Circle((vessel_cx, vessel_cz), R,
                          fill=False, edgecolor='r', linewidth=2, label='Vessel')
plt.gca().add_patch(vessel_circle)

# Draw all ROI positions
for roi_idx in range(num_rois):
    roi_x = roi_x_positions[roi_idx]
    half_roi = roi_size / 2
    roi_rect = plt.Rectangle((roi_x - half_roi, vessel_cz - half_roi),
                             roi_size, roi_size,
                             fill=False, edgecolor='lime', linewidth=1.5, linestyle='--')
    plt.gca().add_patch(roi_rect)
    plt.text(roi_x, vessel_cz - 1.2, f'{roi_idx+1}',
            color='white', fontsize=9, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'roi_layout.png'), dpi=150)

# ==========================================================
# Save CSV Files
# ==========================================================
frame_rate_hz = int(1/dt)

# CSV File 1: NCC data
csv_filename_1 = 'ncc_data.csv'
csv_filepath_1 = os.path.join(results_dir, csv_filename_1)
with open(csv_filepath_1, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)

    header = ['Frame', 'Time(s)']
    for roi_idx in range(num_rois):
        header.append(f'ROI_{roi_idx+1}_NCC(x={roi_x_positions[roi_idx]:.1f}mm)')
    header.append('Average_NCC')
    writer.writerow(header)

    for frame in range(num_frames):
        row = [frame + 1, (frame + 1) * dt]
        for roi_idx in range(num_rois):
            row.append(f'{all_roi_ncc[roi_idx, frame]:.6f}')
        row.append(f'{np.mean(all_roi_ncc[:, frame]):.6f}')
        writer.writerow(row)

print(f'NCC data saved to: {csv_filepath_1}')

# CSV File 2: Velocity profile
csv_filename_2 = 'velocity_profile.csv'
csv_filepath_2 = os.path.join(results_dir, csv_filename_2)
with open(csv_filepath_2, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)

    writer.writerow(['ROI', 'X_Position(mm)', 'Theoretical_Velocity(mm/s)',
                     'Measured_Velocity(mm/s)', 'Abs_Error(mm/s)', 'Rel_Error(%)'])

    for roi_idx in range(num_rois):
        x_pos = roi_x_positions[roi_idx]
        theo_vel = theoretical_velocities[roi_idx]
        meas_vel = all_roi_velocity_x[roi_idx]
        abs_error = abs(meas_vel - theo_vel)
        if theo_vel > 0:
            rel_error = (abs_error / theo_vel) * 100
        else:
            rel_error = 0

        writer.writerow([roi_idx+1, f'{x_pos:.2f}', f'{theo_vel:.4f}', f'{meas_vel:.4f}',
                        f'{abs_error:.4f}', f'{rel_error:.2f}'])

print(f'Velocity profile saved to: {csv_filepath_2}')

# CSV File 3: Summary statistics
csv_filename_3 = 'summary.csv'
csv_filepath_3 = os.path.join(results_dir, csv_filename_3)
with open(csv_filepath_3, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)

    writer.writerow(['Parameter', 'Value', 'Unit'])
    writer.writerow(['Imaging Mode', 'Multi-Angle Plane Wave', ''])
    writer.writerow(['Steering Angles', str(PLANE_WAVE_ANGLES), 'degrees'])
    writer.writerow(['Number of ROIs', num_rois, ''])
    writer.writerow(['Number of Frames', num_frames, ''])
    writer.writerow(['Frame Rate', frame_rate_hz, 'Hz'])
    writer.writerow(['Time Step (dt)', f'{dt:.4f}', 's'])
    writer.writerow(['ROI Size', f'{roi_size:.2f}', 'mm'])
    writer.writerow(['Search Window Size', f'{search_window_size:.2f}', 'mm'])
    writer.writerow(['Vessel Radius (R)', f'{R:.2f}', 'mm'])
    writer.writerow(['Speckle Size (wavelength)', f'{speckle_size:.4f}', 'mm'])
    writer.writerow([])
    writer.writerow(['Velocity Measurements', '', ''])
    writer.writerow(['Theoretical Center Velocity (Vmax)', f'{Vmax:.2f}', 'mm/s'])
    writer.writerow(['Measured Center Velocity', f'{measured_center_velocity:.4f}', 'mm/s'])
    writer.writerow(['Mean Velocity (all ROIs)', f'{mean_measured_velocity:.4f}', 'mm/s'])
    writer.writerow(['Std Velocity (all ROIs)', f'{std_measured_velocity:.4f}', 'mm/s'])
    writer.writerow(['Absolute Error at Center', f'{abs(measured_center_velocity - Vmax):.4f}', 'mm/s'])
    writer.writerow(['Relative Error at Center', f'{abs(measured_center_velocity - Vmax) / Vmax * 100:.2f}', '%'])

print(f'Summary statistics saved to: {csv_filepath_3}')
print('All CSV files saved successfully!')

# ==========================================================
# Numerical Comparison Table
# ==========================================================
print('\n======================================================')
print('Blood Flow X-direction Velocity Profile Comparison Table')
print('======================================================')
print('ROI | X_Pos(mm) | Theoretical(mm/s) | Measured(mm/s) | Abs Error | Rel Error(%)')
print('----|-----------|-------------------|----------------|-----------|---------------')

for roi_idx in range(num_rois):
    x_pos = roi_x_positions[roi_idx]
    theo_vel = theoretical_velocities[roi_idx]
    meas_vel = all_roi_velocity_x[roi_idx]
    abs_error = abs(meas_vel - theo_vel)
    if theo_vel > 0:
        rel_error = (abs_error / theo_vel) * 100
    else:
        rel_error = 0

    print(f'{roi_idx+1:3d} | {x_pos:8.2f}  |     {theo_vel:8.2f}      |   {meas_vel:8.2f}   |  {abs_error:6.3f}  |    {rel_error:6.2f}')

print('----|-----------|-------------------|----------------|-----------|---------------')
print(f'Overall Statistics:')
print(f'  * Theoretical Center Velocity (Vmax): {Vmax:.2f} mm/s')
print(f'  * Measured Center Velocity:           {measured_center_velocity:.2f} mm/s')
print(f'  * Mean Velocity (all ROIs):           {mean_measured_velocity:.2f} mm/s')
print(f'  * Std Velocity (all ROIs):            {std_measured_velocity:.3f} mm/s')
print(f'  * Absolute Error at Center:           {abs(measured_center_velocity - Vmax):.3f} mm/s')
print(f'  * Relative Error at Center:           {abs(measured_center_velocity - Vmax) / Vmax * 100:.2f}%')
print('======================================================')

print(f'\n✓ All results saved to {results_dir}/')
print(f'  - Video: speckle_tracking_animation.avi')
print(f'  - Figures: delay_pattern.png, multi_angle_images.png, ncc_curves_all_rois.png, ')
print(f'             velocity_profile_comparison.png, roi_layout.png')
print(f'  - CSV files: ncc_data.csv, velocity_profile.csv, summary.csv')
print('\nPlane wave speckle tracking analysis complete!')

plt.show()
