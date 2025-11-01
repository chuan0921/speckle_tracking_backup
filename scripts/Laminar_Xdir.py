import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.signal import hilbert
from scipy.io import savemat
import cv2
import warnings
import csv
import os

# Enable interactive mode for real-time plotting
plt.ion()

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


# Define simulation parameters
fx = 5e6  # Center frequency: 5 MHz
c = 1540  # Speed of sound in tissue (m/s)
wavelength = c / fx
gap = 0.01e-3
N_elements = 2

# ------------------------------
# index, x1, y1, z1, x2, y2, z2, x3, y3, z3, x4, y4, z4, material, width, height, dummy, dummy, dummy
# ------------------------------
# Using two rows (2 elements) data
data = np.array([
    [1, -0.3e-3 - gap/2, (6e-3+gap)/2 - (2e-3) - gap, 0, -0.3e-3 - gap/2, (-6e-3-gap)/2, 0, -gap/2, (-6e-3-gap)/2, 0, -gap/2, (-6e-3-gap)/2 + (2e-3), 0, 1, 0.3e-3, 6e-3+gap, 0, 0, 0],
    [2, -0.3e-3 - gap/2, (6e-3+gap)/2, 0, -gap/2, (6e-3+gap)/2, 0, -gap/2, (-6e-3-gap)/2 + 2e-3 + gap, 0, -0.3e-3 - gap/2, (6e-3+gap)/2 - (2e-3), 0, 1, 0.3e-3, 6e-3+gap, 0, 0, 0]
])

# Calculate element centers (x, y, z) using four corners averaged
element_centers = np.zeros((N_elements, 3))
for i in range(N_elements):
    x_coords = [data[i, 1], data[i, 4], data[i, 7], data[i, 10]]
    y_coords = [data[i, 2], data[i, 5], data[i, 8], data[i, 11]]
    z_coords = [data[i, 3], data[i, 6], data[i, 9], data[i, 12]]
    element_centers[i, :] = [np.mean(x_coords), np.mean(y_coords), np.mean(z_coords)]

# Define odd and even element indices (Python uses 0-based indexing)
odd_idx = np.arange(0, N_elements, 2)  # [0] in this case
even_idx = np.arange(1, N_elements, 2)  # [1] in this case

print('Initial odd element center(s):')
for i in odd_idx:
    print(f'  {element_centers[i, 0]:.6f}  {element_centers[i, 1]:.6f}  {element_centers[i, 2]:.6f}')

print('Initial even element center(s):')
for i in even_idx:
    print(f'  {element_centers[i, 0]:.6f}  {element_centers[i, 1]:.6f}  {element_centers[i, 2]:.6f}')

# Calculate lateral pitch (X direction) - using element width
# For X-direction motion detection, we use lateral spacing
odd_x = np.mean(element_centers[odd_idx, 0])
even_x = np.mean(element_centers[even_idx, 0])
x_distance = abs(odd_x - even_x) * 1e3  # Convert to mm

# If x_distance is too small, use element width as the effective lateral pitch
if x_distance < 0.01:  # Less than 0.01mm
    element_width = 0.3  # mm, from the data definition
    x_distance = element_width
    print(f'Using element width as lateral pitch (x) = {x_distance:.4f} mm')
else:
    print(f'Lateral pitch (x) = {x_distance:.4f} mm')

# ------------------------------
# Grid definition (common for all iterations)
# ------------------------------
x_size = 10
z_size = 13
dx = 0.02
x = np.arange(-x_size/2, x_size/2 + dx, dx)
z = np.arange(0, z_size + dx, dx)
X, Z = np.meshgrid(x, z)

# ------------------------------
# Define vessel center and multiple ROIs for speckle tracking
# ------------------------------
vessel_cx = 0
vessel_cz = z_size / 2

# ROI parameters for speckle tracking
speckle_size = wavelength * 1e3  # Convert to mm, approximately 0.3mm
num_rois = 10
roi_size = 1.5  # mm, to contain at least 10 speckles
search_window_size = roi_size * 2  # 3mm, 2x ROI size

# Create 10 ROIs uniformly distributed across vessel diameter
# From -5mm to +5mm in x direction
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
all_roi_ncc = np.zeros((num_rois, num_frames))  # NCC for each ROI
all_roi_displacement_x = np.zeros((num_rois, num_frames))  # X displacement
all_roi_displacement_z = np.zeros((num_rois, num_frames))  # Z displacement
all_roi_velocity_x = np.zeros(num_rois)  # Final X velocity for each ROI

# Storage for first and last frame scatterer positions
x_scatter_first = None
z_scatter_first = None
x_scatter_last = None
z_scatter_last = None

# Create results directory (one level up from scripts/)
results_dir = os.path.join('..', 'results')
if not os.path.exists(results_dir):
    os.makedirs(results_dir)
    print(f'Created results directory: {results_dir}/')
else:
    print(f'Using existing results directory: {results_dir}/')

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

    # Store initial positions for first iteration
    if iter_idx == 0:
        x_scatter_first = x_scatter.copy()
        z_scatter_first = z_scatter.copy()
        y_scatter_first = y_scatter.copy()

    # Generate reference image using odd elements
    ref_centers = element_centers.copy()
    composite_image_ref = np.zeros(X.shape)

    for tx in odd_idx:
        for rx in odd_idx:
            sub_image = np.zeros(X.shape)
            for s in range(num_scatterers):
                # Calculate delays
                tx_delay = np.sqrt((x_scatter[s] - ref_centers[tx, 0])**2 +
                                 (y_scatter[s] - ref_centers[tx, 1])**2 +
                                 (z_scatter[s] - ref_centers[tx, 2])**2) / c
                rx_delay = np.sqrt((x_scatter[s] - ref_centers[rx, 0])**2 +
                                 (y_scatter[s] - ref_centers[rx, 1])**2 +
                                 (z_scatter[s] - ref_centers[rx, 2])**2) / c
                total_delay = tx_delay + rx_delay

                # Calculate directivity
                r_tx = np.array([x_scatter[s] - ref_centers[tx, 0],
                               y_scatter[s] - ref_centers[tx, 1],
                               z_scatter[s] - ref_centers[tx, 2]])
                r_rx = np.array([x_scatter[s] - ref_centers[rx, 0],
                               y_scatter[s] - ref_centers[rx, 1],
                               z_scatter[s] - ref_centers[rx, 2]])
                directivity_tx = r_tx[2] / np.linalg.norm(r_tx)
                directivity_rx = r_rx[2] / np.linalg.norm(r_rx)
                directivity_orig = directivity_tx * directivity_rx
                directivity = directivity_orig**(1 - p_comp)

                # Elevational weight
                elev_weight = np.exp(-(y_scatter[s]**2) / (2 * sigma_y**2))

                # PSF parameters
                sigma_x = 0.3
                sigma_z = 0.3
                phase = 2*np.pi*fx*total_delay

                # Calculate PSF
                psf = (amplitudes[s] * directivity * elev_weight *
                      np.exp(-(((X - x_scatter[s])**2)/(2*sigma_x**2) +
                              ((Z - z_scatter[s])**2)/(2*sigma_z**2))) *
                      np.cos(2*np.pi*fx/c * (Z - z_scatter[s]) + phase))

                sub_image += psf

            composite_image_ref += sub_image

    # Apply Hilbert transform to get envelope
    env_ref = np.abs(hilbert(composite_image_ref, axis=0))
    env_norm_ref = env_ref / np.max(env_ref)
    ref_image = np.maximum(20*np.log10(env_norm_ref + 1e-10), -30)

    # Extract reference ROIs from frame 1 (template for speckle tracking)
    roi_templates = []
    roi_indices_list = []

    print(f'\nExtracting {num_rois} ROI templates from reference frame...')
    for roi_idx in range(num_rois):
        roi_x = roi_x_positions[roi_idx]
        roi_z = roi_z_position

        # Extract ROI using envelope image (better for NCC)
        roi_template, roi_indices = extract_roi(env_norm_ref, roi_x, roi_z,
                                                roi_size, x, z)
        roi_templates.append(roi_template)
        roi_indices_list.append(roi_indices)

        print(f'  ROI {roi_idx+1}: x={roi_x:.2f}mm, z={roi_z:.2f}mm, size={roi_template.shape}')

    print(f'All ROI templates extracted successfully.\n')

    # Initialize video writer and figure for first iteration
    moving_centers = element_centers.copy()
    if iter_idx == 0:
        # Create video writer in results folder
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        video = cv2.VideoWriter(os.path.join(results_dir, 'speckle_tracking_animation.avi'),
                               fourcc, 10.0, (800, 600))
        fig_frames = plt.figure(figsize=(12, 8), num='Speckle Tracking - Multi-ROI')

    # Frame loop
    for frame in range(num_frames):
        # Update scatterer positions in X direction
        x_scatter = x_scatter + x_move_speed

        # Store final positions for first iteration
        if iter_idx == 0 and frame == num_frames - 1:
            x_scatter_last = x_scatter.copy()
            z_scatter_last = z_scatter.copy()
            y_scatter_last = y_scatter.copy()

        # Generate even element image
        composite_image_even = np.zeros(X.shape)
        for tx in even_idx:
            for rx in even_idx:
                sub_image = np.zeros(X.shape)
                for s in range(num_scatterers):
                    # Calculate delays
                    tx_delay = np.sqrt((x_scatter[s] - moving_centers[tx, 0])**2 +
                                     (y_scatter[s] - moving_centers[tx, 1])**2 +
                                     (z_scatter[s] - moving_centers[tx, 2])**2) / c
                    rx_delay = np.sqrt((x_scatter[s] - moving_centers[rx, 0])**2 +
                                     (y_scatter[s] - moving_centers[rx, 1])**2 +
                                     (z_scatter[s] - moving_centers[rx, 2])**2) / c
                    total_delay = tx_delay + rx_delay

                    # Calculate directivity
                    r_tx = np.array([x_scatter[s] - moving_centers[tx, 0],
                                   y_scatter[s] - moving_centers[tx, 1],
                                   z_scatter[s] - moving_centers[tx, 2]])
                    r_rx = np.array([x_scatter[s] - moving_centers[rx, 0],
                                   y_scatter[s] - moving_centers[rx, 1],
                                   z_scatter[s] - moving_centers[rx, 2]])
                    directivity_tx = r_tx[2] / np.linalg.norm(r_tx)
                    directivity_rx = r_rx[2] / np.linalg.norm(r_rx)
                    directivity_orig = directivity_tx * directivity_rx
                    directivity = directivity_orig**(1 - p_comp)

                    # Elevational weight
                    elev_weight = np.exp(-(y_scatter[s]**2) / (2 * sigma_y**2))

                    # PSF parameters
                    sigma_x = 0.3
                    sigma_z = 0.3
                    phase = 2*np.pi*fx*total_delay

                    # Calculate PSF
                    psf = (amplitudes[s] * directivity * elev_weight *
                          np.exp(-(((X - x_scatter[s])**2)/(2*sigma_x**2) +
                                  ((Z - z_scatter[s])**2)/(2*sigma_z**2))) *
                          np.cos(2*np.pi*fx/c * (Z - z_scatter[s]) + phase))

                    sub_image += psf

                composite_image_even += sub_image

        # Apply Hilbert transform to get envelope
        env_even = np.abs(hilbert(composite_image_even, axis=0))
        env_norm_even = env_even / np.max(env_even)
        even_image = np.maximum(20*np.log10(env_norm_even + 1e-10), -30)

        # ===== Speckle Tracking: Search for each ROI in current frame =====
        for roi_idx in range(num_rois):
            roi_template = roi_templates[roi_idx]
            roi_x = roi_x_positions[roi_idx]
            roi_z = roi_z_position

            # Perform NCC search in search window
            best_ncc, best_x, best_z = ncc_search(roi_template, env_norm_even,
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
            # Print progress for a few ROIs
            print(f'  Frame {frame+1:02d}/{num_frames}:', end='')
            for roi_idx in [0, num_rois//2, num_rois-1]:  # Show first, middle, last
                ncc_val = all_roi_ncc[roi_idx, frame]
                dx = all_roi_displacement_x[roi_idx, frame]
                print(f' ROI{roi_idx+1}(NCC={ncc_val:.3f}, dx={dx:.3f}mm)', end='')
            print()

        # Generate video frame for first iteration
        if iter_idx == 0:
            plt.figure(fig_frames.number)
            plt.clf()
            plt.imshow(even_image, extent=[x[0], x[-1], z[-1], z[0]],
                      cmap='gray', aspect='auto')
            plt.colorbar(label='Intensity (dB)')
            plt.xlabel('Lateral Distance (mm)')
            plt.ylabel('Axial Distance (mm)')

            # Calculate average NCC for this frame
            avg_ncc = np.mean(all_roi_ncc[:, frame])
            plt.title(f'Frame {frame+1}/{num_frames}: Multi-ROI Speckle Tracking (Avg NCC = {avg_ncc:.3f})')

            # Draw vessel circle
            vessel_circle = plt.Circle((vessel_cx, vessel_cz), R,
                                      fill=False, edgecolor='r', linewidth=2, label='Vessel')
            plt.gca().add_patch(vessel_circle)

            # Draw all ROI positions
            for roi_idx in range(num_rois):
                roi_x_ref = roi_x_positions[roi_idx]
                roi_z_ref = roi_z_position
                half_roi = roi_size / 2

                # Draw reference ROI position (green dashed)
                roi_rect_ref = plt.Rectangle((roi_x_ref - half_roi, roi_z_ref - half_roi),
                                            roi_size, roi_size,
                                            fill=False, edgecolor='lime', linewidth=1,
                                            linestyle='--', alpha=0.6)
                plt.gca().add_patch(roi_rect_ref)

                # Draw tracked ROI position (yellow solid)
                tracked_x = roi_x_ref + all_roi_displacement_x[roi_idx, frame]
                tracked_z = roi_z_ref + all_roi_displacement_z[roi_idx, frame]
                roi_rect_tracked = plt.Rectangle((tracked_x - half_roi, tracked_z - half_roi),
                                                roi_size, roi_size,
                                                fill=False, edgecolor='yellow', linewidth=1.5)
                plt.gca().add_patch(roi_rect_tracked)

                # Draw displacement arrow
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

            # Convert matplotlib figure to image for video
            fig_frames.canvas.draw()
            buffer_rgb = np.frombuffer(fig_frames.canvas.tostring_rgb(), dtype=np.uint8)
            width, height = fig_frames.canvas.get_width_height()

            # Calculate actual dimensions from buffer size
            total_pixels = len(buffer_rgb) // 3
            expected_pixels = width * height

            if total_pixels != expected_pixels:
                # Canvas size differs from get_width_height() - recalculate actual dimensions
                aspect_ratio = width / height
                actual_width = int(np.sqrt(total_pixels * aspect_ratio))
                actual_height = total_pixels // actual_width
                img = buffer_rgb.reshape((actual_height, actual_width, 3))
            else:
                img = buffer_rgb.reshape((height, width, 3))

            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, (800, 600))
            video.write(img)

            # Update display in real-time (like MATLAB's drawnow)
            plt.pause(0.01)

    # ==========================================================
    # Calculate Velocities from Multi-ROI Tracking Results
    # ==========================================================
    print('\n======================================================')
    print('Calculating Velocities from ROI Tracking')
    print('======================================================')

    # For each ROI, calculate velocity from displacement
    for roi_idx in range(num_rois):
        # Get final displacement at last frame
        final_disp_x = all_roi_displacement_x[roi_idx, -1]
        final_time = (num_frames - 1) * dt

        # Calculate x-direction velocity (mm/s)
        velocity_x = final_disp_x / final_time
        all_roi_velocity_x[roi_idx] = velocity_x

        # Calculate theoretical velocity at this position
        roi_x_pos = roi_x_positions[roi_idx]
        r_pos = np.abs(roi_x_pos)  # Distance from vessel center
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
# Final Analysis and Visualization Section
# ==========================================================
# Close video if it was created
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

# Use a colormap to distinguish different ROIs
colors = plt.cm.jet(np.linspace(0, 1, num_rois))

for roi_idx in range(num_rois):
    plt.plot(np.arange(1, num_frames+1), all_roi_ncc[roi_idx, :],
             '-o', color=colors[roi_idx], linewidth=2, markersize=4,
             label=f'ROI {roi_idx+1} (x={roi_x_positions[roi_idx]:.1f}mm)')

plt.grid(True, alpha=0.3)
plt.xlabel('Frame Number', fontsize=12)
plt.ylabel('NCC Value', fontsize=12)
plt.title('Normalized Cross-Correlation for All ROIs vs Frame Number', fontsize=14)
plt.legend(loc='best', ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'ncc_curves_all_rois.png'), dpi=150)

# ==========================================================
# Visualization 2: Velocity Profile Comparison
# ==========================================================
fig_velocity = plt.figure(figsize=(12, 8), num='Velocity Profile Comparison')

# Calculate theoretical velocities for all ROI positions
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
         marker='o', markersize=8, label='Measured Profile (NCC Tracking)')

# Mark vessel boundaries
plt.axvline(-R, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Vessel Boundary')
plt.axvline(R, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
plt.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)

# Add error bars
velocity_errors = np.abs(all_roi_velocity_x - theoretical_velocities)
for roi_idx in range(num_rois):
    plt.plot([roi_x_positions[roi_idx], roi_x_positions[roi_idx]],
             [theoretical_velocities[roi_idx], all_roi_velocity_x[roi_idx]],
             'b--', alpha=0.5, linewidth=1)

plt.grid(True, alpha=0.3)
plt.xlabel('X Position (mm)', fontsize=12)
plt.ylabel('X-direction Velocity (mm/s)', fontsize=12)
plt.title(f'Blood Flow Velocity Profile (Vmax={Vmax:.1f} mm/s, R={R:.1f} mm)', fontsize=14)
plt.legend(loc='upper right', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'velocity_profile_comparison.png'), dpi=150)

# ==========================================================
# Save Data to Results Folder
# ==========================================================
frame_rate_hz = int(1/dt)
filename = f'Vmax_{Vmax:.1f}_FrameRate_{frame_rate_hz}Hz_ROI_{roi_size:.1f}mm_multiROI_results.mat'
filepath = os.path.join(results_dir, filename)

save_dict = {
    'num_rois': num_rois,
    'roi_x_positions': roi_x_positions,
    'roi_size': roi_size,
    'search_window_size': search_window_size,
    'all_roi_ncc': all_roi_ncc,
    'all_roi_displacement_x': all_roi_displacement_x,
    'all_roi_displacement_z': all_roi_displacement_z,
    'all_roi_velocity_x': all_roi_velocity_x,
    'theoretical_velocities': theoretical_velocities,
    'Vmax': Vmax,
    'dt': dt,
    'num_frames': num_frames,
    'R': R,
    'mean_measured_velocity': mean_measured_velocity,
    'std_measured_velocity': std_measured_velocity,
    'measured_center_velocity': measured_center_velocity
}

savemat(filepath, save_dict)
print(f'MATLAB data saved to: {filepath}')

# ==========================================================
# Save CSV Files to Results Folder
# ==========================================================

# CSV File 1: Frame-by-frame NCC data for all ROIs
csv_filename_1 = f'Vmax_{Vmax:.1f}_FrameRate_{frame_rate_hz}Hz_ROI_{roi_size:.1f}mm_ncc_data.csv'
csv_filepath_1 = os.path.join(results_dir, csv_filename_1)
with open(csv_filepath_1, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)

    # Header row
    header = ['Frame', 'Time(s)']
    for roi_idx in range(num_rois):
        header.append(f'ROI_{roi_idx+1}_NCC(x={roi_x_positions[roi_idx]:.1f}mm)')
    header.append('Average_NCC')
    writer.writerow(header)

    # Data rows
    for frame in range(num_frames):
        row = [frame + 1, (frame + 1) * dt]  # Frame number (1-based), Time
        for roi_idx in range(num_rois):
            row.append(f'{all_roi_ncc[roi_idx, frame]:.6f}')
        row.append(f'{np.mean(all_roi_ncc[:, frame]):.6f}')
        writer.writerow(row)

print(f'NCC data saved to: {csv_filepath_1}')

# CSV File 2: Velocity profile comparison (measured vs theoretical)
csv_filename_2 = f'Vmax_{Vmax:.1f}_FrameRate_{frame_rate_hz}Hz_ROI_{roi_size:.1f}mm_velocity_profile.csv'
csv_filepath_2 = os.path.join(results_dir, csv_filename_2)
with open(csv_filepath_2, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)

    # Header row
    writer.writerow(['ROI', 'X_Position(mm)', 'Theoretical_Velocity(mm/s)',
                     'Measured_Velocity(mm/s)', 'Abs_Error(mm/s)', 'Rel_Error(%)'])

    # Data rows for each ROI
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
csv_filename_3 = f'Vmax_{Vmax:.1f}_FrameRate_{frame_rate_hz}Hz_ROI_{roi_size:.1f}mm_summary.csv'
csv_filepath_3 = os.path.join(results_dir, csv_filename_3)
with open(csv_filepath_3, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)

    writer.writerow(['Parameter', 'Value', 'Unit'])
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
# Additional Visualization: ROI Layout
# ==========================================================
fig_roi_layout = plt.figure(figsize=(10, 7.5), num='ROI Layout Visualization')
plt.imshow(ref_image, extent=[x[0], x[-1], z[-1], z[0]],
          cmap='gray', aspect='auto')
plt.colorbar(label='Intensity (dB)')
plt.xlabel('Lateral Distance (mm)')
plt.ylabel('Axial Distance (mm)')
plt.title('Multi-ROI Layout for Speckle Tracking')

# Vessel boundary (circle)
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
# Numerical Comparison Table Output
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

print('\n✓ All results saved to results/ folder:')
print(f'  - Video: speckle_tracking_animation.avi')
print(f'  - Figures: ncc_curves_all_rois.png, velocity_profile_comparison.png, roi_layout.png')
print(f'  - MATLAB data: {filename}')
print(f'  - CSV files: {csv_filename_1}, {csv_filename_2}, {csv_filename_3}')
print('\nSpeckle tracking analysis complete!')

plt.show()
