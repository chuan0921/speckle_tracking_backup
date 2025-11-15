"""
Speckle Tracking Velocity Analysis Script

This script loads pre-generated ultrasound images and performs
speckle tracking analysis to estimate velocity profiles.

Usage:
    python analyze_velocity.py <path_to_simulation_data.npz>

    If no path provided, searches for the latest simulation in ../results/

Output:
    - CSV files with NCC data, displacement, and velocity results
    - Visualization figures (NCC curves, velocity profiles, etc.)
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import sys
from glob import glob


# ==========================================================
# Speckle Tracking Functions
# ==========================================================

def extract_roi(image, center_x, center_z, roi_size, x_grid, z_grid):
    """Extract ROI from image at specified center position"""
    half_size = roi_size / 2

    x_min_idx = np.argmin(np.abs(x_grid - (center_x - half_size)))
    x_max_idx = np.argmin(np.abs(x_grid - (center_x + half_size)))
    z_min_idx = np.argmin(np.abs(z_grid - (center_z - half_size)))
    z_max_idx = np.argmin(np.abs(z_grid - (center_z + half_size)))

    roi = image[z_min_idx:z_max_idx+1, x_min_idx:x_max_idx+1]

    return roi, (z_min_idx, z_max_idx, x_min_idx, x_max_idx)


def compute_ncc(template, search_region):
    """Compute normalized cross-correlation"""
    template_norm = (template - np.mean(template)) / (np.std(template) + 1e-10)
    search_norm = (search_region - np.mean(search_region)) / (np.std(search_region) + 1e-10)
    ncc_value = np.mean(template_norm * search_norm)
    return ncc_value


def ncc_search(template, search_image, search_center_x, search_center_z,
               search_window_size, x_grid, z_grid):
    """Search for best match of template in search window using NCC"""
    template_h, template_w = template.shape
    half_window = search_window_size / 2

    x_min_idx = np.argmin(np.abs(x_grid - (search_center_x - half_window)))
    x_max_idx = np.argmin(np.abs(x_grid - (search_center_x + half_window)))
    z_min_idx = np.argmin(np.abs(z_grid - (search_center_z - half_window)))
    z_max_idx = np.argmin(np.abs(z_grid - (search_center_z + half_window)))

    best_ncc = -1
    best_x = search_center_x
    best_z = search_center_z

    for z_idx in range(z_min_idx, z_max_idx - template_h + 1):
        for x_idx in range(x_min_idx, x_max_idx - template_w + 1):
            candidate = search_image[z_idx:z_idx+template_h, x_idx:x_idx+template_w]

            if candidate.shape != template.shape:
                continue

            ncc_val = compute_ncc(template, candidate)

            if ncc_val > best_ncc:
                best_ncc = ncc_val
                best_z = z_grid[z_idx + template_h // 2]
                best_x = x_grid[x_idx + template_w // 2]

    return best_ncc, best_x, best_z


# ==========================================================
# Analysis Functions
# ==========================================================

def analyze_velocity(data_filepath, roi_size=1.5, search_window_size=3.0, num_rois=11):
    """
    Perform speckle tracking analysis on pre-generated images

    Parameters:
    -----------
    data_filepath : str
        Path to simulation_data.npz file
    roi_size : float
        ROI size in mm (default: 1.5)
    search_window_size : float
        Search window size in mm (default: 3.0)
    num_rois : int
        Number of ROIs to track (default: 10)

    Returns:
    --------
    results : dict
        Dictionary containing all analysis results
    """
    print('\n' + '='*70)
    print('SPECKLE TRACKING VELOCITY ANALYSIS')
    print('='*70)
    print(f'Loading data from: {data_filepath}')

    # Load data
    data = np.load(data_filepath, allow_pickle=True)

    env_ref = data['ref_envelope']
    moving_envelopes = data['moving_envelopes']
    x = data['x_grid']
    z = data['z_grid']
    vessel_cx = float(data['vessel_cx'])
    vessel_cz = float(data['vessel_cz'])
    R = float(data['R'])
    Vmax = float(data['Vmax'])
    dt = float(data['dt'])
    num_frames = int(data['num_frames'])
    wavelength = float(data['wavelength'])

    print(f'\n--- Loaded Data ---')
    print(f'Reference envelope: {env_ref.shape}')
    print(f'Moving envelopes: {moving_envelopes.shape}')
    print(f'Grid: {len(x)} x {len(z)} pixels')
    print(f'Number of frames: {num_frames}')
    print(f'Time step: {dt:.4f} s')
    print(f'Vessel: center=({vessel_cx:.1f}, {vessel_cz:.1f}) mm, R={R:.1f} mm')
    print(f'Max velocity: {Vmax:.1f} mm/s')

    # Analysis parameters
    speckle_size = wavelength  # mm
    roi_x_positions = np.linspace(-5, 5, 11)
    roi_z_position = vessel_cz

    print(f'\n--- Analysis Parameters ---')
    print(f'ROI size: {roi_size:.2f} mm x {roi_size:.2f} mm')
    print(f'Speckle size: {speckle_size:.3f} mm')
    print(f'Speckles per ROI: ~{(roi_size/speckle_size)**2:.1f}')
    print(f'Search window size: {search_window_size:.2f} mm')
    print(f'Number of ROIs: {num_rois}')

    # Extract ROI templates from reference frame
    print(f'\n--- Extracting ROI Templates ---')
    roi_templates = []

    for roi_idx in range(num_rois):
        roi_x = roi_x_positions[roi_idx]
        roi_z = roi_z_position

        roi_template, _ = extract_roi(env_ref, roi_x, roi_z, roi_size, x, z)
        roi_templates.append(roi_template)

        print(f'  ROI {roi_idx+1}: x={roi_x:.2f}mm, z={roi_z:.2f}mm, size={roi_template.shape}')

    # Initialize storage arrays
    all_roi_ncc = np.zeros((num_rois, num_frames))
    all_roi_displacement_x = np.zeros((num_rois, num_frames))
    all_roi_displacement_z = np.zeros((num_rois, num_frames))

    # Perform speckle tracking
    print(f'\n--- Performing Speckle Tracking ---')

    for frame in range(num_frames):
        env_frame = moving_envelopes[frame]

        for roi_idx in range(num_rois):
            roi_template = roi_templates[roi_idx]
            roi_x = roi_x_positions[roi_idx]
            roi_z = roi_z_position

            best_ncc, best_x, best_z = ncc_search(roi_template, env_frame,
                                                   roi_x, roi_z,
                                                   search_window_size, x, z)

            disp_x = best_x - roi_x
            disp_z = best_z - roi_z

            all_roi_ncc[roi_idx, frame] = best_ncc
            all_roi_displacement_x[roi_idx, frame] = disp_x
            all_roi_displacement_z[roi_idx, frame] = disp_z

        if (frame + 1) % 10 == 0 or frame == 0:
            center_roi_idx = len(roi_x_positions) // 2
            print(f'  Frame {frame+1}/{num_frames}: Center NCC = {all_roi_ncc[center_roi_idx, frame]:.3f}')

    # Calculate velocities (2D: vx and vz)
    print(f'\n--- Calculating 2D Velocities (vx, vz) ---')
    all_roi_velocity_x = np.zeros(num_rois)
    all_roi_velocity_z = np.zeros(num_rois)
    all_roi_velocity_mag = np.zeros(num_rois)
    all_roi_avg_ncc = np.zeros(num_rois)

    for roi_idx in range(num_rois):
        # ====================================
        # X-direction velocity (主要流動方向)
        # ====================================
        mean_disp_x = np.mean(all_roi_displacement_x[roi_idx, 1:])  # Skip frame 0
        velocity_x = mean_disp_x / dt
        all_roi_velocity_x[roi_idx] = velocity_x

        # ====================================
        # Z-direction velocity (應該接近0，用於驗證)
        # ====================================
        mean_disp_z = np.mean(all_roi_displacement_z[roi_idx, 1:])  # Skip frame 0
        velocity_z = mean_disp_z / dt
        all_roi_velocity_z[roi_idx] = velocity_z

        # ====================================
        # Velocity magnitude (速度大小)
        # ====================================
        velocity_mag = np.sqrt(velocity_x**2 + velocity_z**2)
        all_roi_velocity_mag[roi_idx] = velocity_mag

        # Calculate average NCC for this ROI across all frames
        avg_ncc = np.mean(all_roi_ncc[roi_idx, :])
        all_roi_avg_ncc[roi_idx] = avg_ncc

        # Print with vz validation
        print(f'  ROI {roi_idx+1}: vx={velocity_x:+.3f} mm/s, vz={velocity_z:+.3f} mm/s (expect~0), '
              f'|v|={velocity_mag:.3f} mm/s, ncc={avg_ncc:.3f}')

        # Warning if vz is unexpectedly large
        if abs(velocity_z) > 0.5:
            print(f'    ⚠ WARNING: |vz| = {abs(velocity_z):.3f} mm/s is large! Possible tracking error.')

    # Calculate theoretical velocities
    theoretical_velocities = np.zeros(num_rois)
    for roi_idx in range(num_rois):
        r_pos = np.abs(roi_x_positions[roi_idx])
        if r_pos <= R:
            theoretical_velocities[roi_idx] = Vmax * (1 - (r_pos / R)**2)
        else:
            theoretical_velocities[roi_idx] = 0

    # Print summary
    print(f'\n--- Velocity Results ---')
    for roi_idx in range(num_rois):
        print(f'  ROI {roi_idx+1} (x={roi_x_positions[roi_idx]:+.2f}mm): '
              f'Measured={all_roi_velocity_x[roi_idx]:.3f} mm/s, '
              f'Theoretical={theoretical_velocities[roi_idx]:.3f} mm/s')

    # Package results
    results = {
        'roi_x_positions': roi_x_positions,
        'roi_z_position': roi_z_position,
        'roi_size': roi_size,
        'search_window_size': search_window_size,
        'all_roi_ncc': all_roi_ncc,
        'all_roi_avg_ncc': all_roi_avg_ncc,
        'all_roi_displacement_x': all_roi_displacement_x,
        'all_roi_displacement_z': all_roi_displacement_z,
        'all_roi_velocity_x': all_roi_velocity_x,
        'theoretical_velocities': theoretical_velocities,
        'num_frames': num_frames,
        'dt': dt,
        'Vmax': Vmax,
        'R': R,
        'wavelength': wavelength,
        'x_grid': x,
        'z_grid': z,
        'vessel_cx': vessel_cx,
        'vessel_cz': vessel_cz,
        'env_ref': env_ref
    }

    return results


def plot_velocity_arrows_1D(results, figures_dir):
    """
    Plot 1D velocity field with arrows showing x-direction flow

    Parameters:
    -----------
    results : dict
        Results dictionary from analyze_velocity()
    figures_dir : str
        Directory to save figure
    """
    print(f'  Generating 1D velocity vector plot...')

    # Extract data
    env_ref = results['env_ref']
    x_grid = results['x_grid']
    z_grid = results['z_grid']
    roi_x_positions = results['roi_x_positions']
    roi_z_position = results['roi_z_position']
    roi_size = results['roi_size']
    velocity_x = results['all_roi_velocity_x']
    R = results['R']
    vessel_cx = results['vessel_cx']
    vessel_cz = results['vessel_cz']
    Vmax = results['Vmax']

    # Convert to dB scale for visualization
    env_norm = env_ref / np.max(env_ref)
    image_db = np.maximum(20*np.log10(env_norm + 1e-10), -30)

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 10))

    # Display B-mode image
    im = ax.imshow(image_db, cmap='gray', aspect='auto',
                   extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                   vmin=-30, vmax=0, alpha=0.7)

    # Draw vessel boundary (circle)
    theta = np.linspace(0, 2*np.pi, 100)
    vessel_x = vessel_cx + R * np.cos(theta)
    vessel_z = vessel_cz + R * np.sin(theta)
    ax.plot(vessel_x, vessel_z, 'c--', linewidth=2, label='Vessel Boundary')

    # Draw ROI boxes
    roi_half = roi_size / 2
    for roi_idx, roi_x in enumerate(roi_x_positions):
        # ROI rectangle
        rect = plt.Rectangle((roi_x - roi_half, roi_z_position - roi_half),
                             roi_size, roi_size,
                             linewidth=1.5, edgecolor='yellow', facecolor='none',
                             alpha=0.6)
        ax.add_patch(rect)

    # Draw velocity arrows
    # Scale factor for arrow length (adjust to make arrows visible)
    arrow_scale = 0.3  # mm per (mm/s)

    # Create colormap for velocity magnitude
    velocities_normalized = velocity_x / (Vmax + 1e-10)
    colors = plt.cm.jet(velocities_normalized)

    for roi_idx, roi_x in enumerate(roi_x_positions):
        vel_x = velocity_x[roi_idx]

        # Arrow starting point (ROI center)
        start_x = roi_x
        start_z = roi_z_position

        # Arrow direction (only x direction)
        dx = vel_x * arrow_scale
        dz = 0  # No z-component for 1D flow

        # Draw arrow
        ax.arrow(start_x, start_z, dx, dz,
                head_width=0.3, head_length=0.2,
                fc=colors[roi_idx], ec=colors[roi_idx],
                linewidth=2.5, alpha=0.9,
                length_includes_head=True)

        # Add velocity text label
        ax.text(start_x, start_z - 0.8, f'{vel_x:.1f}',
               ha='center', va='top', fontsize=9, color='white',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.6))

    # Add colorbar for velocity magnitude
    sm = plt.cm.ScalarMappable(cmap='jet',
                               norm=plt.Normalize(vmin=0, vmax=Vmax))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='Velocity (mm/s)')

    # Add reference arrow for scale
    ref_arrow_x = x_grid[-1] - 2
    ref_arrow_z = z_grid[0] + 1
    ref_vel = Vmax
    ax.arrow(ref_arrow_x, ref_arrow_z, ref_vel * arrow_scale, 0,
            head_width=0.3, head_length=0.2,
            fc='red', ec='red', linewidth=2.5, alpha=0.9,
            length_includes_head=True)
    ax.text(ref_arrow_x + ref_vel * arrow_scale / 2, ref_arrow_z - 0.5,
           f'{ref_vel:.1f} mm/s',
           ha='center', va='top', fontsize=10, color='red',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.8))

    # Labels and title
    ax.set_xlabel('X Position (mm)', fontsize=13)
    ax.set_ylabel('Z Position (mm)', fontsize=13)
    ax.set_title(f'1D Velocity Field - X-direction Flow (Vmax={Vmax:.1f} mm/s)',
                fontsize=15, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_path = os.path.join(figures_dir, 'velocity_vector_1D.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f'  1D velocity vector plot saved: {output_path}')


def save_results(results, output_dir):
    """Save analysis results to CSV files and figures"""
    print(f'\n--- Saving Results to {output_dir}/ ---')

    # Create subdirectories
    analysis_dir = os.path.join(output_dir, 'analysis_results')
    figures_dir = os.path.join(output_dir, 'figures')
    os.makedirs(analysis_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # Extract results
    num_rois = len(results['roi_x_positions'])
    num_frames = results['num_frames']

    # 1. Save NCC data
    ncc_df = pd.DataFrame(results['all_roi_ncc'].T,
                          columns=[f'ROI_{i+1}' for i in range(num_rois)])
    ncc_df.insert(0, 'Frame', range(1, num_frames+1))
    ncc_df.insert(1, 'Time_s', np.arange(num_frames) * results['dt'])
    ncc_df['Average_NCC'] = ncc_df.iloc[:, 2:].mean(axis=1)

    ncc_filepath = os.path.join(analysis_dir, 'ncc_data.csv')
    ncc_df.to_csv(ncc_filepath, index=False)
    print(f'  NCC data saved: {ncc_filepath}')

    # 2. Save velocity profile
    velocity_df = pd.DataFrame({
        'ROI': range(1, num_rois+1),
        'X_Position_mm': results['roi_x_positions'],
        'Theoretical_Velocity_mm_s': results['theoretical_velocities'],
        'Measured_Velocity_mm_s': results['all_roi_velocity_x'],
        'Avg_NCC': results['all_roi_avg_ncc'],
        'Abs_Error_mm_s': np.abs(results['all_roi_velocity_x'] - results['theoretical_velocities']),
        'Rel_Error_percent': np.abs(results['all_roi_velocity_x'] - results['theoretical_velocities']) /
                             (results['theoretical_velocities'] + 1e-10) * 100
    })

    velocity_filepath = os.path.join(analysis_dir, 'velocity_profile.csv')
    velocity_df.to_csv(velocity_filepath, index=False)
    print(f'  Velocity profile saved: {velocity_filepath}')

    # 3. Save summary statistics
    center_roi_idx = num_rois // 2
    measured_center_velocity = results['all_roi_velocity_x'][center_roi_idx]
    mean_ncc = np.mean(results['all_roi_ncc'])

    summary_df = pd.DataFrame({
        'Parameter': ['ROI_size_mm', 'Search_window_mm', 'Num_ROIs', 'Num_frames',
                     'Vmax_theoretical', 'Vmax_measured', 'Mean_NCC',
                     'Center_error_mm_s', 'Center_error_percent'],
        'Value': [results['roi_size'], results['search_window_size'], num_rois, num_frames,
                 results['Vmax'], measured_center_velocity, mean_ncc,
                 abs(measured_center_velocity - results['Vmax']),
                 abs(measured_center_velocity - results['Vmax']) / results['Vmax'] * 100]
    })

    summary_filepath = os.path.join(analysis_dir, 'summary.csv')
    summary_df.to_csv(summary_filepath, index=False)
    print(f'  Summary saved: {summary_filepath}')

    # 4. Generate figures
    print(f'\n--- Generating Figures ---')

    # Figure 1: NCC curves
    fig = plt.figure(figsize=(14, 8))
    colors = plt.cm.jet(np.linspace(0, 1, num_rois))
    for roi_idx in range(num_rois):
        plt.plot(range(1, num_frames+1), results['all_roi_ncc'][roi_idx, :],
                '-o', color=colors[roi_idx], linewidth=2, markersize=4,
                label=f'ROI {roi_idx+1} (x={results["roi_x_positions"][roi_idx]:.1f}mm)')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Frame Number', fontsize=12)
    plt.ylabel('NCC Value', fontsize=12)
    plt.title('Normalized Cross-Correlation vs Frame Number', fontsize=14)
    plt.legend(loc='best', ncol=2, fontsize=9)
    plt.tight_layout()
    ncc_fig_path = os.path.join(figures_dir, 'ncc_curves.png')
    plt.savefig(ncc_fig_path, dpi=150)
    plt.close()
    print(f'  NCC curves saved: {ncc_fig_path}')

    # Figure 2: Velocity profile
    fig = plt.figure(figsize=(12, 8))
    plt.plot(results['roi_x_positions'], results['theoretical_velocities'],
            'k-', linewidth=3, marker='s', markersize=8, label='Theoretical Profile')
    plt.plot(results['roi_x_positions'], results['all_roi_velocity_x'],
            'r-', linewidth=2.5, marker='o', markersize=8, label='Measured Profile')
    plt.axvline(-results['R'], color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Vessel Boundary')
    plt.axvline(results['R'], color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    plt.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.grid(True, alpha=0.3)
    plt.xlabel('X Position (mm)', fontsize=12)
    plt.ylabel('X-direction Velocity (mm/s)', fontsize=12)
    plt.title(f'Velocity Profile (Vmax={results["Vmax"]:.1f} mm/s, R={results["R"]:.1f} mm)', fontsize=14)
    plt.legend(loc='upper right', fontsize=11)
    plt.tight_layout()
    vel_fig_path = os.path.join(figures_dir, 'velocity_profile.png')
    plt.savefig(vel_fig_path, dpi=150)
    plt.close()
    print(f'  Velocity profile saved: {vel_fig_path}')

    # Figure 3: 1D Velocity Vectors
    plot_velocity_arrows_1D(results, figures_dir)

    print(f'\n All results saved to: {output_dir}/')


# ==========================================================
# Main
# ==========================================================

def main():
    # Determine input file
    if len(sys.argv) > 1:
        data_filepath = sys.argv[1]
    else:
        # Find latest simulation
        results_pattern = os.path.join('..', 'results', 'planewave_*', 'images', 'simulation_data.npz')
        matches = sorted(glob(results_pattern))
        if not matches:
            print('Error: No simulation data found!')
            print('Please run generate_images.py first.')
            sys.exit(1)
        data_filepath = matches[-1]
        print(f'Using latest simulation: {data_filepath}')

    # Perform analysis
    results = analyze_velocity(data_filepath)

    # Save results
    output_dir = os.path.dirname(os.path.dirname(data_filepath))
    save_results(results, output_dir)

    print('\n' + '='*70)
    print('ANALYSIS COMPLETE')
    print('='*70 + '\n')


if __name__ == '__main__':
    main()
