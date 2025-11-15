"""
Ultrasound Image Saving and Visualization

Handles all visualization and file I/O operations for ultrasound image data.
Imports computation functions from generate_images module.

Usage: Called by generate_images.py via save_all_outputs()
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, welch
import cv2
from PIL import Image
import pandas as pd
import os

from generate_images import analyze_rf_spectrum


# ==========================================================
# Rayleigh Distribution Verification Functions
# ==========================================================

def rayleigh_fit(data):
    """Estimate Rayleigh parameter sigma"""
    sigma = np.sqrt(np.mean(data**2) / 2)
    return sigma


def rayleigh_pdf(r, sigma):
    """Rayleigh PDF"""
    return (r / sigma**2) * np.exp(-r**2 / (2 * sigma**2))


def plot_rayleigh_comparison(data, title, save_path):
    """Plot histogram vs Rayleigh distribution"""
    data_clean = data[np.isfinite(data) & (data > 0)]
    sigma_est = rayleigh_fit(data_clean)

    fig = plt.figure(figsize=(10, 6))
    counts, bins, _ = plt.hist(data_clean, bins=50, density=True,
                                alpha=0.7, color='blue', edgecolor='black',
                                label='Actual Data')

    r_theory = np.linspace(0, np.max(data_clean), 200)
    pdf_theory = rayleigh_pdf(r_theory, sigma_est)
    plt.plot(r_theory, pdf_theory, 'r-', linewidth=2.5,
             label=f'Rayleigh PDF (σ={sigma_est:.4f})')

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
    plt.close(fig)


# ==========================================================
# RF Spectrum Plotting Functions
# ==========================================================

def plot_rf_signal_and_spectrum(rf_data, z_grid, fx, c, save_path):
    """Plot RF A-line and frequency spectrum"""
    result = analyze_rf_spectrum(rf_data, z_grid, fx, c)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(z_grid, result['rf_aline'], 'b-', linewidth=0.5)
    ax1.set_xlabel('Depth (mm)', fontsize=12)
    ax1.set_ylabel('RF Amplitude (a.u.)', fontsize=12)
    ax1.set_title('RF A-Line Signal (Center)', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([z_grid[0], z_grid[-1]])

    ax2.plot(result['freq_axis'], result['spectrum'], 'r-', linewidth=2)
    ax2.axhline(y=-6, color='g', linestyle='--', linewidth=1, label='-6dB threshold')
    ax2.axvline(x=result['center_freq_measured'], color='b', linestyle='--',
                linewidth=1.5, label=f"Peak: {result['center_freq_measured']:.2f} MHz")
    ax2.axvline(x=fx/1e6, color='orange', linestyle=':', linewidth=1.5,
                label=f"Theoretical: {fx/1e6:.2f} MHz")

    ax2.set_xlabel('Frequency (MHz)', fontsize=12)
    ax2.set_ylabel(' (dB)', fontsize=12)
    ax2.set_title('RF Frequency Spectrum', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    ax2.set_xlim([0, min(15, np.max(result['freq_axis']))])
    ax2.set_ylim([-40, 5])

    info_text = f"Measured Center Freq: {result['center_freq_measured']:.2f} MHz\n"
    info_text += f"Theoretical Center Freq: {fx/1e6:.2f} MHz\n"
    info_text += f"Error: {abs(result['center_freq_measured'] - fx/1e6):.2f} MHz\n"
    info_text += f"-6dB Bandwidth: {result['bandwidth_6db']:.2f} MHz\n"
    info_text += f"Axial Resolution: {result['axial_resolution']:.3f} mm"

    ax2.text(0.98, 0.02, info_text, transform=ax2.transAxes,
             fontsize=9, verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return result


def plot_2d_rf_spectrum(rf_data, z_grid, x_grid, fx, c, save_path):
    """Plot 2D spectrogram: depth vs frequency"""
    rf_averaged = np.mean(rf_data, axis=1)
    dz = (z_grid[1] - z_grid[0]) * 1e-3
    dt = dz / c
    fs = 1 / dt
    window_size = min(128, len(rf_averaged)//4)
    overlap = window_size // 2

    frequencies, times, Sxx = spectrogram(
        rf_averaged,
        fs=fs,
        window='hann',
        nperseg=window_size,
        noverlap=overlap,
        scaling='spectrum'
    )

    frequencies_mhz = frequencies / 1e6
    depth_samples = times * c * 1000

    Sxx_db = 10 * np.log10(Sxx + 1e-10)
    Sxx_db -= np.max(Sxx_db)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(depth_samples, frequencies_mhz, Sxx_db,
                       shading='auto', cmap='jet', vmin=-40, vmax=0)

    ax.axhline(y=fx/1e6, color='white', linestyle='--', linewidth=2,
               label=f'Theoretical: {fx/1e6:.1f} MHz')

    ax.set_xlabel('Depth (mm)', fontsize=12)
    ax.set_ylabel('Frequency (MHz)', fontsize=12)
    ax.set_title('2D RF Spectrum (Depth vs Frequency)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.set_ylim([0, min(15, np.max(frequencies_mhz))])

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Power (dB)', fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_spi_map(rf_data, z_grid, x_grid, c, fc_mhz=6.0, save_path='spi_map.png'):
    """Calculate and plot Spectral Power Index (SPI) map"""
    dz = (z_grid[1] - z_grid[0]) * 1e-3
    fs = c / dz
    fc = fc_mhz * 1e6

    spi_map = np.zeros((len(z_grid), len(x_grid)))

    for xi in range(len(x_grid)):
        rf_line = rf_data[:, xi]
        f, Pxx = welch(rf_line, fs=fs, nperseg=256)
        total_power = np.trapz(Pxx, f)
        high_power = np.trapz(Pxx[f > fc], f[f > fc])
        spi_map[:, xi] = high_power / total_power if total_power > 0 else 0

    spi_map = np.clip(spi_map, 0, 1)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(spi_map, extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                   aspect='auto', cmap='jet', vmin=0, vmax=1)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Spectral Power Index (SPI)', fontsize=12)

    ax.set_xlabel('Lateral (mm)', fontsize=12)
    ax.set_ylabel('Depth (mm)', fontsize=12)
    ax.set_title(f'Spectral Power Index (f > {fc_mhz:.1f} MHz)', fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ==========================================================
# Video Generation Functions
# ==========================================================

def create_comparison_video(ref_envelope, moving_envelopes, x_grid, z_grid,
                            video_path, fps=10):
    """Create side-by-side comparison video (MP4)"""
    print('\n--- Comparison Video ---')
    num_frames = moving_envelopes.shape[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.imshow(ref_envelope, cmap='gray', aspect='auto',
               extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
               vmin=-30, vmax=0)
    ax1.set_xlabel('X (mm)', fontsize=11)
    ax1.set_ylabel('Z (mm)', fontsize=11)
    ax1.set_title('Reference Frame', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    im2 = ax2.imshow(moving_envelopes[0], cmap='gray', aspect='auto',
                     extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                     vmin=-30, vmax=0)
    ax2.set_xlabel('X (mm)', fontsize=11)
    ax2.set_ylabel('Z (mm)', fontsize=11)
    title2 = ax2.set_title('Moving Frame: 1/50', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    fig.canvas.draw()
    width = int(fig.bbox.bounds[2])
    height = int(fig.bbox.bounds[3])

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    if not video_writer.isOpened():
        print(f'  Error: Could not open video writer')
        return

    for frame_idx in range(num_frames):
        im2.set_data(moving_envelopes[frame_idx])
        title2.set_text(f'Moving Frame: {frame_idx+1}/{num_frames}')
        fig.canvas.draw()
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img_array = img_array.reshape(height, width, 3)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        video_writer.write(img_bgr)

    video_writer.release()
    plt.close(fig)
    print(f'  MP4: {num_frames} frames, {fps} fps')


def create_comparison_gif(ref_envelope, moving_envelopes, x_grid, z_grid,
                         gif_path, fps=10):
    """Create side-by-side comparison animation (GIF)"""
    print('\n--- Comparison GIF ---')
    num_frames = moving_envelopes.shape[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.imshow(ref_envelope, cmap='gray', aspect='auto',
               extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
               vmin=-30, vmax=0)
    ax1.set_xlabel('X (mm)', fontsize=11)
    ax1.set_ylabel('Z (mm)', fontsize=11)
    ax1.set_title('Reference Frame', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    im2 = ax2.imshow(moving_envelopes[0], cmap='gray', aspect='auto',
                     extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                     vmin=-30, vmax=0)
    ax2.set_xlabel('X (mm)', fontsize=11)
    ax2.set_ylabel('Z (mm)', fontsize=11)
    title2 = ax2.set_title('Moving Frame: 1/50', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    fig.canvas.draw()
    width = int(fig.bbox.bounds[2])
    height = int(fig.bbox.bounds[3])

    frames = []
    for frame_idx in range(num_frames):
        im2.set_data(moving_envelopes[frame_idx])
        title2.set_text(f'Moving Frame: {frame_idx+1}/{num_frames}')
        fig.canvas.draw()
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img_array = img_array.reshape(height, width, 3)
        pil_image = Image.fromarray(img_array)
        frames.append(pil_image)

    plt.close(fig)

    duration = int(1000 / fps)
    frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=True)

    file_size_mb = os.path.getsize(gif_path) / (1024 * 1024)
    print(f'  GIF: {num_frames} frames, {fps} fps, {file_size_mb:.1f}MB')


# ==========================================================
# Unified Save Interface
# ==========================================================

def save_all_outputs(results_base, images_dir, metadata_dir, figures_dir,
                     all_env_ref, all_moving_envelopes,
                     all_rf_ref, all_moving_rf,
                     ref_image_db, moving_images_db,
                     x_grid, z_grid,
                     amplitudes, rf_spectrum_result,
                     vessel_cx, vessel_cz, R, Vmax, dt,
                     num_frames, wavelength, config,
                     fx, c, num_scatterers, x_size, z_size, dx,
                     sigma_y, p_comp, PLANE_WAVE_ANGLES, num_iterations=1,
                     PRF=None, f_number=None):
    """Unified interface for all visualization and I/O operations"""

    env_norm_ref = all_env_ref[0]
    rf_data_ref = all_rf_ref[0]

    # Rayleigh distribution plots
    print('\n--- Distributions & Spectrum ---')
    plot_rayleigh_comparison(
        np.abs(amplitudes),
        'Scatterer Amplitude Distribution vs Rayleigh',
        os.path.join(figures_dir, 'rayleigh_amplitudes.png')
    )

    plot_rayleigh_comparison(
        env_norm_ref.flatten(),
        'Image Envelope Distribution vs Rayleigh',
        os.path.join(figures_dir, 'rayleigh_envelope.png')
    )

    # RF spectrum plots
    rf_spectrum_result = plot_rf_signal_and_spectrum(
        rf_data_ref, z_grid, fx, c,
        os.path.join(figures_dir, 'rf_spectrum.png')
    )
    print(f'  fc: {rf_spectrum_result["center_freq_measured"]:.2f} MHz, BW: {rf_spectrum_result["bandwidth_6db"]:.2f} MHz')

    plot_2d_rf_spectrum(
        rf_data_ref, z_grid, x_grid, fx, c,
        os.path.join(figures_dir, 'rf_spectrum_2d.png')
    )
    plot_spi_map(
        rf_data_ref, z_grid, x_grid, c,
        fc_mhz=10,
        save_path=os.path.join(figures_dir, 'spi_map.png')
    )
    print('  Done')

    # Save NPZ data
    print('\n--- Saving Data ---')
    npz_filepath = os.path.join(images_dir, 'simulation_data.npz')
    np.savez_compressed(
        npz_filepath,
        all_ref_envelope=all_env_ref,
        all_moving_envelopes=all_moving_envelopes,
        all_ref_rf=all_rf_ref,
        all_moving_rf=all_moving_rf,
        x_grid=x_grid,
        z_grid=z_grid,
        vessel_cx=vessel_cx,
        vessel_cz=vessel_cz,
        R=R,
        Vmax=Vmax,
        dt=dt,
        num_frames=num_frames,
        num_iterations=num_iterations,
        wavelength=wavelength,
        config=config
    )
    print(f'  Saved: {num_iterations} iterations, {num_frames} frames, {all_env_ref.shape[1:]} pixels')

    # Save simulation parameters CSV
    params_df = pd.DataFrame({
        'Parameter': ['fx', 'c', 'wavelength', 'x_size', 'z_size', 'dx',
                     'num_scatterers', 'num_frames', 'num_iterations', 'dt', 'Vmax', 'R',
                     'sigma_y', 'p_comp', 'plane_wave_angles', 'PRF', 'f_number', 'frame_rate'],
        'Value': [fx, c, wavelength*1e3, x_size, z_size, dx,
                 num_scatterers, num_frames, num_iterations, dt, Vmax, R,
                 sigma_y, p_comp, str(PLANE_WAVE_ANGLES), PRF if PRF else 'N/A',
                 f_number if f_number else 'N/A', 1/dt if dt > 0 else 'N/A'],
        'Unit': ['Hz', 'm/s', 'mm', 'mm', 'mm', 'mm',
                '', '', '', 's', 'mm/s', 'mm',
                'mm', '', 'degrees', 'Hz', '', 'Hz']
    })
    params_filepath = os.path.join(metadata_dir, 'simulation_params.csv')
    params_df.to_csv(params_filepath, index=False)

    # Generate MP4 video
    video_filepath = os.path.join(images_dir, 'comparison_animation.mp4')
    create_comparison_video(
        ref_image_db,
        moving_images_db,
        x_grid,
        z_grid,
        video_filepath,
        fps=10
    )

    # Generate GIF animation
    gif_filepath = os.path.join(images_dir, 'comparison_animation.gif')
    create_comparison_gif(
        ref_image_db,
        moving_images_db,
        x_grid,
        z_grid,
        gif_filepath,
        fps=10
    )

    # Summary
    print('\n' + '='*70)
    print('COMPLETE')
    print('='*70)
    print(f'Results: {results_base}/')
    print(f'  Images: simulation_data.npz, MP4, GIF')
    print(f'  Metadata: element_config.csv, simulation_params.csv')
    print(f'  Figures: rayleigh (2), rf_spectrum (2), spi_map')
    print(f'\nNext: Run analyze_velocity.py for speckle tracking')
    print('='*70 + '\n')
