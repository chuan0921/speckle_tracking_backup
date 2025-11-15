"""
GPU-accelerated speckle tracking velocity analysis

Usage: python analyze_velocity_gpu.py <data.npz> [gpu_id]
Output: CSV (NCC, velocity), figures (curves, profiles)
"""

import os
import sys
from tempfile import template

if len(sys.argv) > 2:
    gpu_id = sys.argv[2]
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import cupy as cp
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from glob import glob


def extract_roi(image, center_x, center_z, roi_size, x_grid, z_grid):
    """Extract ROI at center position"""
    half_size = roi_size / 2

    x_min_idx = cp.argmin(cp.abs(x_grid - (center_x - half_size)))
    x_max_idx = cp.argmin(cp.abs(x_grid - (center_x + half_size)))
    z_min_idx = cp.argmin(cp.abs(z_grid - (center_z - half_size)))
    z_max_idx = cp.argmin(cp.abs(z_grid - (center_z + half_size)))

    x_min_idx = int(x_min_idx)
    x_max_idx = int(x_max_idx)
    z_min_idx = int(z_min_idx)
    z_max_idx = int(z_max_idx)

    roi = image[z_min_idx:z_max_idx+1, x_min_idx:x_max_idx+1]

    return roi, (z_min_idx, z_max_idx, x_min_idx, x_max_idx)


def compute_ncc_gpu(template, search_region):
    """Compute normalized cross-correlation"""
    template_norm = (template - cp.mean(template)) / (cp.std(template) + 1e-10)
    search_norm = (search_region - cp.mean(search_region)) / (cp.std(search_region) + 1e-10)
    # ncc_value = cp.mean(template_norm * search_norm) # 整張圖比整張圖」的 NCC
    ncc_value = cp.sum(template_norm * search_norm) / (template.size - 1) # 單次 NCC 比對
    return ncc_value


def ncc_search_gpu(template, search_image, search_center_x, search_center_z,
                   search_window_size, x_grid, z_grid):
    """Vectorized NCC search"""
    template_h, template_w = template.shape
    half_window = search_window_size / 2

    x_min_idx = int(cp.argmin(cp.abs(x_grid - (search_center_x - half_window))))
    x_max_idx = int(cp.argmin(cp.abs(x_grid - (search_center_x + half_window))))
    z_min_idx = int(cp.argmin(cp.abs(z_grid - (search_center_z - half_window))))
    z_max_idx = int(cp.argmin(cp.abs(z_grid - (search_center_z + half_window))))

    search_h = z_max_idx - z_min_idx - template_h 
    search_w = x_max_idx - x_min_idx - template_w 

    if search_h <= 0 or search_w <= 0:
        return 0.0, search_center_x, search_center_z

    template_mean = cp.mean(template)
    template_std = cp.std(template)
    template_norm = (template - template_mean) / (template_std + 1e-10)

    z_indices = cp.arange(search_h)[:, cp.newaxis] + z_min_idx
    x_indices = cp.arange(search_w)[cp.newaxis, :] + x_min_idx

    z_start = z_indices[:, :, cp.newaxis, cp.newaxis]
    x_start = x_indices[:, :, cp.newaxis, cp.newaxis]
    z_offset = cp.arange(template_h)[cp.newaxis, cp.newaxis, :, cp.newaxis]
    x_offset = cp.arange(template_w)[cp.newaxis, cp.newaxis, cp.newaxis, :]

    all_z_idx = z_start + z_offset
    all_x_idx = x_start + x_offset

    candidates = search_image[all_z_idx, all_x_idx]

    candidates_mean = cp.mean(candidates, axis=(2, 3), keepdims=True)
    candidates_std = cp.std(candidates, axis=(2, 3), keepdims=True)
    # candidates_norm = (candidates - candidates_mean) / (candidates_std + 1e-10)
    # ncc_map = cp.mean(candidates_norm * template_norm[cp.newaxis, cp.newaxis, :, :], axis=(2, 3))
    template_mean = cp.mean(template)
    template_std = cp.std(template)
    candidates_std = cp.where(candidates_std < 1e-6, 1e-6, candidates_std)
    template_std = cp.where(template_std < 1e-6, 1e-6, template_std)
    num = cp.sum(
        (candidates - candidates_mean) * (template - template_mean),
        axis=(2, 3)
    )
    den = cp.sqrt(
        cp.sum((candidates - candidates_mean)**2, axis=(2, 3)) *
        cp.sum((template - template_mean)**2)
    )
    ncc_map = num / (den + 1e-10)


    best_idx = cp.argmax(ncc_map)
    best_i = int(best_idx // search_w)
    best_j = int(best_idx % search_w)

    best_ncc = float(ncc_map[best_i, best_j])
    best_z = float(z_grid[z_min_idx + best_i + template_h // 2])
    best_x = float(x_grid[x_min_idx + best_j + template_w // 2])

    return best_ncc, best_x, best_z


def analyze_velocity(data_filepath, roi_size=1.5, search_window_size=3.0, num_rois=11):
    """Speckle tracking analysis with iteration averaging"""
    gpu_id = os.environ.get('CUDA_VISIBLE_DEVICES', 'Unknown')
    print(f'\nSpeckle Tracking (GPU {gpu_id}): {data_filepath}')

    data = np.load(data_filepath, allow_pickle=True)

    all_env_ref_np = data['all_ref_envelope']
    all_moving_envelopes_np = data['all_moving_envelopes']
    x_np = data['x_grid']
    z_np = data['z_grid']
    vessel_cx = float(data['vessel_cx'])
    vessel_cz = float(data['vessel_cz'])
    R = float(data['R'])
    Vmax = float(data['Vmax'])
    dt = float(data['dt'])
    num_frames = int(data['num_frames'])
    num_iterations = int(data['num_iterations'])
    wavelength = float(data['wavelength'])

    all_env_ref = cp.asarray(all_env_ref_np)
    all_moving_envelopes = cp.asarray(all_moving_envelopes_np)
    x = cp.asarray(x_np)
    z = cp.asarray(z_np)

    print(f'Data: {num_iterations} iters, {num_frames} frames, {len(x)}x{len(z)} grid')

    speckle_size = wavelength
    vessel_radius = R
    roi_x_positions = np.linspace(-vessel_radius, vessel_radius, 11)
    roi_z_position = vessel_cz

    print(f'ROI: {roi_size:.2f}mm, search: {search_window_size:.2f}mm, {num_rois} ROIs')

    all_iterations_ncc = cp.zeros((num_iterations, num_rois, num_frames))
    all_iterations_displacement_x = cp.zeros((num_iterations, num_rois, num_frames))
    all_iterations_displacement_z = cp.zeros((num_iterations, num_rois, num_frames))

    print(f'\nTracking:')

    for iteration in range(num_iterations):
        print(f'  Iter {iteration+1}/{num_iterations}', end='', flush=True)

        env_ref = all_env_ref[iteration]
        moving_envelopes = all_moving_envelopes[iteration]

        roi_templates = []
        for roi_idx in range(num_rois):
            roi_x = roi_x_positions[roi_idx]
            roi_z = roi_z_position
            roi_template, _ = extract_roi(env_ref, roi_x, roi_z, roi_size, x, z)
            roi_templates.append(roi_template)

        for frame in range(num_frames):
            env_frame = moving_envelopes[frame]

            for roi_idx in range(num_rois):
                roi_template = roi_templates[roi_idx]
                roi_x = roi_x_positions[roi_idx]
                roi_z = roi_z_position

                best_ncc, best_x, best_z = ncc_search_gpu(roi_template, env_frame,
                                                          roi_x, roi_z,
                                                          search_window_size, x, z)

                disp_x = best_x - roi_x
                disp_z = best_z - roi_z

                all_iterations_ncc[iteration, roi_idx, frame] = best_ncc
                all_iterations_displacement_x[iteration, roi_idx, frame] = disp_x
                all_iterations_displacement_z[iteration, roi_idx, frame] = disp_z

        center_roi_idx = len(roi_x_positions) // 2
        ncc_val = float(cp.max(all_iterations_ncc[iteration, center_roi_idx, :]))
        print(f' - max NCC={ncc_val:.3f}')

    print(f'Averaging across iterations...')
    all_roi_ncc = cp.mean(all_iterations_ncc, axis=0)
    all_roi_displacement_x = cp.mean(all_iterations_displacement_x, axis=0)
    all_roi_displacement_z = cp.mean(all_iterations_displacement_z, axis=0)

    print(f'\nCalculating velocities:')
    all_roi_velocity_x = cp.zeros(num_rois)
    all_roi_velocity_z = cp.zeros(num_rois)
    all_roi_velocity_mag = cp.zeros(num_rois)
    all_roi_avg_ncc = cp.zeros(num_rois)

    for roi_idx in range(num_rois):
        instantaneous_disp_x = cp.diff(all_roi_displacement_x[roi_idx, :])
        mean_instant_disp_x = cp.mean(instantaneous_disp_x)
        velocity_x = mean_instant_disp_x / dt
        all_roi_velocity_x[roi_idx] = velocity_x

        instantaneous_disp_z = cp.diff(all_roi_displacement_z[roi_idx, :])
        mean_instant_disp_z = cp.mean(instantaneous_disp_z)
        velocity_z = mean_instant_disp_z / dt
        all_roi_velocity_z[roi_idx] = velocity_z

        velocity_mag = cp.sqrt(velocity_x**2 + velocity_z**2)
        all_roi_velocity_mag[roi_idx] = velocity_mag

        avg_ncc = cp.mean(all_roi_ncc[roi_idx, :])
        all_roi_avg_ncc[roi_idx] = avg_ncc

        vx = float(velocity_x)
        vz = float(velocity_z)
        vmag = float(velocity_mag)
        ncc = float(avg_ncc)

        print(f'  ROI {roi_idx+1}: vx={vx:+.2f} vz={vz:+.2f} |v|={vmag:.2f} ncc={ncc:.3f}')

    theoretical_velocities = np.zeros(num_rois)
    for roi_idx in range(num_rois):
        r_pos = np.abs(roi_x_positions[roi_idx])
        if r_pos <= R:
            theoretical_velocities[roi_idx] = Vmax * (1 - (r_pos / R)**2)
        else:
            theoretical_velocities[roi_idx] = 0

    all_roi_velocity_x_cpu = cp.asnumpy(all_roi_velocity_x)
    results = {
        'roi_x_positions': roi_x_positions,
        'roi_z_position': roi_z_position,
        'roi_size': roi_size,
        'search_window_size': search_window_size,
        'all_roi_ncc': cp.asnumpy(all_roi_ncc),
        'all_roi_avg_ncc': cp.asnumpy(all_roi_avg_ncc),
        'all_roi_displacement_x': cp.asnumpy(all_roi_displacement_x),
        'all_roi_displacement_z': cp.asnumpy(all_roi_displacement_z),
        'all_roi_velocity_x': all_roi_velocity_x_cpu,
        'theoretical_velocities': theoretical_velocities,
        'num_frames': num_frames,
        'dt': dt,
        'Vmax': Vmax,
        'R': R,
        'wavelength': wavelength,
        'x_grid': x_np,
        'z_grid': z_np,
        'vessel_cx': vessel_cx,
        'vessel_cz': vessel_cz,
        'env_ref': all_env_ref_np[0],
        'all_iterations_ncc': cp.asnumpy(all_iterations_ncc),
        'num_iterations': num_iterations
    }

    return results


def plot_ncc_iterations_center_roi(results, figures_dir):
    """Plot NCC iterations for center ROI"""

    all_iterations_ncc = results['all_iterations_ncc']
    num_iterations = results['num_iterations']
    num_frames = results['num_frames']
    roi_x_positions = results['roi_x_positions']

    center_roi_idx = len(roi_x_positions) // 2

    center_ncc_all_iters = all_iterations_ncc[:, center_roi_idx, :]
    center_ncc_avg = np.mean(center_ncc_all_iters, axis=0)

    fig = plt.figure(figsize=(14, 8))

    for iter_idx in range(num_iterations):
        plt.plot(range(1, num_frames+1), center_ncc_all_iters[iter_idx, :],
                '-', color='lightgray', linewidth=1, alpha=0.6)

    plt.plot(range(1, num_frames+1), center_ncc_avg,
            '-', color='darkblue', linewidth=3, label='Average NCC')

    plt.grid(True, alpha=0.3)
    plt.xlabel('Frame Number', fontsize=12)
    plt.ylabel('NCC Value', fontsize=12)
    plt.title(f'NCC Curves for Center ROI (x=0mm) - {num_iterations} Iterations', fontsize=14)
    plt.legend(fontsize=11)
    plt.tight_layout()

    output_path = os.path.join(figures_dir, 'ncc_iterations_center_roi.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'    ncc_iterations_center_roi.png')


def plot_velocity_arrows_1D(results, figures_dir):
    """Plot 1D velocity field with arrows"""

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

    env_norm = env_ref / np.max(env_ref)
    image_db = np.maximum(20*np.log10(env_norm + 1e-10), -30)

    fig, ax = plt.subplots(figsize=(14, 10))

    im = ax.imshow(image_db, cmap='gray', aspect='auto',
                   extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                   vmin=-30, vmax=0, alpha=0.7)

    theta = np.linspace(0, 2*np.pi, 100)
    vessel_x = vessel_cx + R * np.cos(theta)
    vessel_z = vessel_cz + R * np.sin(theta)
    ax.plot(vessel_x, vessel_z, 'c--', linewidth=2, label='Vessel Boundary')

    roi_half = roi_size / 2
    for roi_idx, roi_x in enumerate(roi_x_positions):
        rect = plt.Rectangle((roi_x - roi_half, roi_z_position - roi_half),
                             roi_size, roi_size,
                             linewidth=1.5, edgecolor='yellow', facecolor='none',
                             alpha=0.6)
        ax.add_patch(rect)

    arrow_scale = 0.3

    velocities_normalized = velocity_x / (Vmax + 1e-10)
    colors = plt.cm.jet(velocities_normalized)

    for roi_idx, roi_x in enumerate(roi_x_positions):
        vel_x = velocity_x[roi_idx]

        start_x = roi_x
        start_z = roi_z_position

        dx = vel_x * arrow_scale
        dz = 0

        ax.arrow(start_x, start_z, dx, dz,
                head_width=0.3, head_length=0.2,
                fc=colors[roi_idx], ec=colors[roi_idx],
                linewidth=2.5, alpha=0.9,
                length_includes_head=True)

        ax.text(start_x, start_z - 0.8, f'{vel_x:.1f}',
               ha='center', va='top', fontsize=9, color='white',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.6))

    sm = plt.cm.ScalarMappable(cmap='jet',
                               norm=plt.Normalize(vmin=0, vmax=Vmax))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='Velocity (mm/s)')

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

    ax.set_xlabel('X Position (mm)', fontsize=13)
    ax.set_ylabel('Z Position (mm)', fontsize=13)
    ax.set_title(f'1D Velocity Field - X-direction Flow (Vmax={Vmax:.1f} mm/s)',
                fontsize=15, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = os.path.join(figures_dir, 'velocity_vector_1D.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'    velocity_vector_1D.png')


def save_results(results, output_dir):
    """Save CSV and figures"""
    print(f'\nSaving to {output_dir}/')

    analysis_dir = os.path.join(output_dir, 'analysis_results')
    figures_dir = os.path.join(output_dir, 'figures')
    os.makedirs(analysis_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    num_rois = len(results['roi_x_positions'])
    num_frames = results['num_frames']

    ncc_df = pd.DataFrame(results['all_roi_ncc'].T,
                          columns=[f'ROI_{i+1}' for i in range(num_rois)])
    ncc_df.insert(0, 'Frame', range(1, num_frames+1))
    ncc_df.insert(1, 'Time_s', np.arange(num_frames) * results['dt'])
    ncc_df['Average_NCC'] = ncc_df.iloc[:, 2:].mean(axis=1)

    ncc_filepath = os.path.join(analysis_dir, 'ncc_data.csv')
    ncc_df.to_csv(ncc_filepath, index=False)
    print(f'  CSV: ncc_data.csv')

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
    print(f'  CSV: velocity_profile.csv')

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
    print(f'  CSV: summary.csv\n  Figures:')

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
    print(f'    ncc_curves.png')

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
    print(f'    velocity_profile.png')

    plot_velocity_arrows_1D(results, figures_dir)
    plot_ncc_iterations_center_roi(results, figures_dir)

    print(f'\nDone: {output_dir}/')


def main():
    if len(sys.argv) > 1 and not sys.argv[1].isdigit():
        data_filepath = sys.argv[1]
    else:
        results_pattern = os.path.join('..', 'results', 'planewave_*', 'images', 'simulation_data.npz')
        matches = sorted(glob(results_pattern))
        if not matches:
            print('Error: No simulation data found')
            sys.exit(1)
        data_filepath = matches[-1]

    results = analyze_velocity(data_filepath)
    output_dir = os.path.dirname(os.path.dirname(data_filepath))
    save_results(results, output_dir)


if __name__ == '__main__':
    main()
