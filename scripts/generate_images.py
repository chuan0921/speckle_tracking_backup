"""
Plane Wave Ultrasound Image Generation

Generates ultrasound images using plane wave transmission with zipper transducer.
Outputs NPZ data, MP4/GIF animations, and analysis figures (Rayleigh, RF spectrum, SPI map).

Usage: python generate_images.py
Output: results/planewave_TIMESTAMP/{images, metadata, figures}/
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert, spectrogram, welch
import os
from datetime import datetime
import pandas as pd
import cv2
from PIL import Image

# Import zipper transducer configuration
from zipper_structure import get_zipper_config, print_element_info, save_config_to_csv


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
# RF Spectrum Analysis Functions
# ==========================================================

def analyze_rf_spectrum(rf_data, z_grid, fx, c):
    """Analyze RF spectrum: center freq, bandwidth, axial resolution"""
    center_x_idx = rf_data.shape[1] // 2
    window_width = 10
    start_idx = max(0, center_x_idx - window_width // 2)
    end_idx = min(rf_data.shape[1], center_x_idx + window_width // 2)
    rf_aline = np.mean(rf_data[:, start_idx:end_idx], axis=1)

    dz = (z_grid[1] - z_grid[0]) * 1e-3

    n_fft = len(rf_aline)
    fft_result = np.fft.fft(rf_aline, n=n_fft)
    freq_axis = np.fft.fftfreq(n_fft, d=dz) * c

    positive_freq_idx = freq_axis >= 0
    freq_axis_positive = freq_axis[positive_freq_idx]
    spectrum = np.abs(fft_result[positive_freq_idx])

    spectrum_power = 20 * np.log10(spectrum + 1e-10)
    spectrum_power = spectrum_power - np.max(spectrum_power)

    peak_idx = np.argmax(spectrum)
    center_freq_measured = freq_axis_positive[peak_idx]

    peak_power = spectrum_power[peak_idx]
    threshold_6db = peak_power - 6
    above_threshold = spectrum_power >= threshold_6db

    threshold_indices = np.where(above_threshold)[0]
    if len(threshold_indices) > 0:
        f_low = freq_axis_positive[threshold_indices[0]]
        f_high = freq_axis_positive[threshold_indices[-1]]
        bandwidth_6db = f_high - f_low
    else:
        bandwidth_6db = 0

    wavelength = c / center_freq_measured
    axial_resolution = (wavelength / 2) * 1000

    freq_axis_mhz = freq_axis_positive / 1e6
    center_freq_mhz = center_freq_measured / 1e6
    bandwidth_mhz = bandwidth_6db / 1e6

    return {
        'freq_axis': freq_axis_mhz,
        'spectrum': spectrum_power,
        'rf_aline': rf_aline,
        'center_freq_measured': center_freq_mhz,
        'bandwidth_6db': bandwidth_mhz,
        'axial_resolution': axial_resolution
    }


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
    ax2.set_ylabel('Power (dB)', fontsize=12)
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
    window_size = min(128, len(rf_averaged)//4)
    overlap = window_size // 2

    frequencies, times, Sxx = spectrogram(
        rf_averaged,
        fs=c/dz,
        window='hann',
        nperseg=window_size,
        noverlap=overlap,
        scaling='spectrum'
    )

    frequencies = frequencies * dz * c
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
# Plane Wave Functions
# ==========================================================

def calculate_plane_wave_delays(element_centers, angle_deg, c):
    """Calculate TX delays for plane wave"""
    angle_rad = np.deg2rad(angle_deg)
    x_positions = element_centers[:, 0]
    x_ref = np.mean(x_positions)
    delays = (x_positions - x_ref) * np.sin(angle_rad) / c
    delays = delays - np.min(delays)
    return delays


def generate_plane_wave_image(x_scatter, y_scatter, z_scatter, amplitudes,
                              element_centers, element_indices, angle_deg, X, Z, fx, c,
                              sigma_x, sigma_z, sigma_y, p_comp):
    """Generate US image using plane wave TX + dynamic RX focusing"""
    selected_centers = element_centers[element_indices]
    N_selected = len(element_indices)
    num_scatterers = len(x_scatter)

    tx_delays = calculate_plane_wave_delays(selected_centers, angle_deg, c)
    composite_image = np.zeros(X.shape, dtype=complex)
    element_images = []

    for idx in range(N_selected):
        elem_image = np.zeros(X.shape, dtype=complex)
        elem_pos = selected_centers[idx]
        tx_delay_elem = tx_delays[idx]

        for s in range(num_scatterers):
            angle_rad = np.deg2rad(angle_deg)

            r_tx = np.sqrt((x_scatter[s] - elem_pos[0])**2 +
                          (y_scatter[s] - elem_pos[1])**2 +
                          (z_scatter[s] - elem_pos[2])**2)

            tx_time = tx_delay_elem + r_tx / c

            r_rx = np.sqrt((X - x_scatter[s])**2 +
                          (Z - z_scatter[s])**2 +
                          (y_scatter[s])**2)
            rx_time = r_rx / c

            total_time = tx_time + rx_time

            r_vec = np.array([x_scatter[s] - elem_pos[0],
                             y_scatter[s] - elem_pos[1],
                             z_scatter[s] - elem_pos[2]])
            r_norm = np.linalg.norm(r_vec)
            if r_norm > 0:
                directivity = (r_vec[2] / r_norm) ** (2 * (1 - p_comp))
            else:
                directivity = 0

            elev_weight = np.exp(-(y_scatter[s]**2) / (2 * sigma_y**2))
            phase = 2 * np.pi * fx * total_time
            psf_weight = np.exp(-(((X - x_scatter[s])**2)/(2*sigma_x**2) +
                                 ((Z - z_scatter[s])**2)/(2*sigma_z**2)))

            elem_image += (amplitudes[s] * directivity * elev_weight *
                          psf_weight * np.exp(1j * phase))

        element_images.append(elem_image)

    composite_image = np.sum(element_images, axis=0)
    composite_image = np.real(composite_image)

    return composite_image


# ==========================================================
# Main Simulation
# ==========================================================

def main():
    print('\n' + '='*70)
    print('PLANE WAVE ULTRASOUND IMAGE GENERATION')
    print('='*70)

    # Create results directories
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_base = os.path.join('..', 'results', f'planewave_{timestamp}')
    images_dir = os.path.join(results_base, 'images')
    metadata_dir = os.path.join(results_base, 'metadata')
    figures_dir = os.path.join(results_base, 'figures')

    for directory in [images_dir, metadata_dir, figures_dir]:
        os.makedirs(directory, exist_ok=True)

    print(f'\nResults will be saved to: {results_base}/')

    # ==========================================================
    # Simulation Parameters
    # ==========================================================
    fx = 5e6  # Center frequency: 5 MHz
    c = 1540  # Speed of sound (m/s)
    wavelength = c / fx

    # Plane wave angles
    PLANE_WAVE_ANGLES = [-15, 0, 15]

    # Grid definition
    x_size = 10  # mm
    z_size = 13  # mm
    dx = 0.02    # mm (spatial resolution)
    x = np.arange(-x_size/2, x_size/2 + dx, dx)
    z = np.arange(0, z_size + dx, dx)
    X, Z = np.meshgrid(x, z)

    # Vessel parameters
    vessel_cx = 0
    vessel_cz = z_size / 2
    R = 5  # Vessel radius (mm)
    Vmax = 10  # Maximum velocity (mm/s)

    # Simulation parameters
    num_scatterers = 3000
    y_size = 5  # mm
    sigma_y = 0.3  # mm
    p_comp = 1
    dt = 1 / 100  # Time step (s)
    num_frames = 50

    print(f'\n--- Setup ---')
    print(f'  Grid: {len(x)}x{len(z)} px, dx={dx} mm')
    print(f'  fc={fx/1e6:.1f} MHz, λ={wavelength*1e3:.3f} mm')
    print(f'  Scatterers: {num_scatterers}, Frames: {num_frames}')
    print(f'  PW angles: {PLANE_WAVE_ANGLES}°')

    # ==========================================================
    # Load Transducer Configuration
    # ==========================================================
    config = get_zipper_config(mode='xz_velocity')
    print_element_info(config)

    element_centers = config['element_centers']
    odd_idx = config['odd_idx']
    even_idx = config['even_idx']

    # Save element configuration
    save_config_to_csv(config, os.path.join(metadata_dir, 'element_config.csv'))

    # ==========================================================
    # Generate Scatterers
    # ==========================================================
    print('\n--- Scatterers ---')
    np.random.seed(42)  # Fixed seed for reproducibility

    x_scatter = x_size * np.random.rand(num_scatterers) - x_size/2
    z_scatter = z_size * np.random.rand(num_scatterers)
    y_scatter = y_size * np.random.rand(num_scatterers) - y_size/2
    amplitudes = np.random.randn(num_scatterers) * (1 + 0.5*np.random.rand(num_scatterers))

    # Calculate velocity profile (laminar flow)
    r = np.sqrt((x_scatter - vessel_cx)**2 + (z_scatter - vessel_cz)**2)
    v_profile = Vmax * (1 - (r / R)**2)
    v_profile[r > R] = 0
    x_move_speed = v_profile * dt * 1e-3 # Movement per frame (mm)

    print(f'  {num_scatterers} scatterers (seed=42)')

    # Rayleigh distribution verification - Amplitudes
    print('\n--- Distributions & Spectrum ---')
    plot_rayleigh_comparison(
        np.abs(amplitudes),
        'Scatterer Amplitude Distribution vs Rayleigh',
        os.path.join(figures_dir, 'rayleigh_amplitudes.png')
    )

    # ==========================================================
    # Generate Reference Frame
    # ==========================================================
    print('\n--- Reference Frame ---')
    print(f'  Using odd elements (#{odd_idx[0]})')

    angle_images = []
    for angle in PLANE_WAVE_ANGLES:
        angle_img = generate_plane_wave_image(
            x_scatter, y_scatter, z_scatter, amplitudes,
            element_centers, odd_idx, angle, X, Z, fx, c,
            sigma_x=0.3, sigma_z=0.3, sigma_y=sigma_y, p_comp=p_comp
        )
        angle_images.append(angle_img)

    # Compound images
    composite_image_ref = np.mean(angle_images, axis=0)

    # SAVE RF DATA (before envelope detection)
    rf_data_ref = composite_image_ref.copy()

    # Apply Hilbert transform
    env_ref = np.abs(hilbert(composite_image_ref, axis=0))
    env_norm_ref = env_ref / np.max(env_ref)
    print('  Done')

    # Rayleigh distribution verification - Envelope
    plot_rayleigh_comparison(
        env_norm_ref.flatten(),
        'Image Envelope Distribution vs Rayleigh',
        os.path.join(figures_dir, 'rayleigh_envelope.png')
    )

    # RF Spectrum Analysis
    rf_spectrum_result = plot_rf_signal_and_spectrum(
        rf_data_ref, z, fx, c,
        os.path.join(figures_dir, 'rf_spectrum.png')
    )
    print(f'  fc: {rf_spectrum_result["center_freq_measured"]:.2f} MHz, BW: {rf_spectrum_result["bandwidth_6db"]:.2f} MHz')

    plot_2d_rf_spectrum(
        rf_data_ref, z, x, fx, c,
        os.path.join(figures_dir, 'rf_spectrum_2d.png')
    )
    plot_spi_map(
        rf_data_ref, z, x, c,
        fc_mhz=6.0,
        save_path=os.path.join(figures_dir, 'spi_map.png')
    )
    print('  Done')

    # ==========================================================
    # Generate Moving Frames
    # ==========================================================
    print('\n--- Moving Frames ---')
    print(f'  Using even elements (#{even_idx[0]}), {num_frames} frames')

    moving_envelopes = []
    moving_rf_data = []

    for frame in range(num_frames):
        element_idx = even_idx

        # Update scatterer positions (Frame 0: t=0, Frame 1+: moving)
        if frame >= 1:
            x_scatter = x_scatter + x_move_speed

        # Generate compound image
        angle_images_frame = []
        for angle in PLANE_WAVE_ANGLES:
            angle_img_frame = generate_plane_wave_image(
                x_scatter, y_scatter, z_scatter, amplitudes,
                element_centers, element_idx, angle, X, Z, fx, c,
                sigma_x=0.3, sigma_z=0.3, sigma_y=sigma_y, p_comp=p_comp
            )
            angle_images_frame.append(angle_img_frame)

        composite_image_frame = np.mean(angle_images_frame, axis=0)

        # SAVE RF DATA (before envelope detection)
        moving_rf_data.append(composite_image_frame.copy())

        # Apply Hilbert transform
        env_frame = np.abs(hilbert(composite_image_frame, axis=0))
        env_norm_frame = env_frame / np.max(env_frame)

        moving_envelopes.append(env_norm_frame)

        if (frame + 1) % 10 == 0 or frame == 0:
            print(f'  Frame {frame+1}/{num_frames}')

    moving_envelopes = np.array(moving_envelopes)
    moving_rf_data = np.array(moving_rf_data)
    print(f'  Done ({num_frames} frames)')

    # ==========================================================
    # Save Data
    # ==========================================================
    print('\n--- Saving Data ---')

    # Save images in NPZ format
    npz_filepath = os.path.join(images_dir, 'simulation_data.npz')
    np.savez_compressed(
        npz_filepath,
        ref_envelope=env_norm_ref,
        moving_envelopes=moving_envelopes,
        ref_rf=rf_data_ref,
        moving_rf=moving_rf_data,
        x_grid=x,
        z_grid=z,
        vessel_cx=vessel_cx,
        vessel_cz=vessel_cz,
        R=R,
        Vmax=Vmax,
        dt=dt,
        num_frames=num_frames,
        wavelength=wavelength,
        config=config
    )
    print(f'  Saved: {moving_envelopes.shape[0]} frames, {env_norm_ref.shape}')

    # Save simulation parameters to CSV
    params_df = pd.DataFrame({
        'Parameter': ['fx', 'c', 'wavelength', 'x_size', 'z_size', 'dx',
                     'num_scatterers', 'num_frames', 'dt', 'Vmax', 'R',
                     'sigma_y', 'p_comp', 'plane_wave_angles'],
        'Value': [fx, c, wavelength*1e3, x_size, z_size, dx,
                 num_scatterers, num_frames, dt, Vmax, R,
                 sigma_y, p_comp, str(PLANE_WAVE_ANGLES)],
        'Unit': ['Hz', 'm/s', 'mm', 'mm', 'mm', 'mm',
                '', '', 's', 'mm/s', 'mm',
                'mm', '', 'degrees']
    })
    params_filepath = os.path.join(metadata_dir, 'simulation_params.csv')
    params_df.to_csv(params_filepath, index=False)

    # Convert to dB scale for visualization
    ref_image_db = np.maximum(20*np.log10(env_norm_ref + 1e-10), -30)
    moving_images_db = np.maximum(20*np.log10(moving_envelopes + 1e-10), -30)

    # ==========================================================
    # Generate Comparison Video
    # ==========================================================
    video_filepath = os.path.join(images_dir, 'comparison_animation.mp4')
    create_comparison_video(
        ref_image_db,
        moving_images_db,
        x,
        z,
        video_filepath,
        fps=10
    )

    # ==========================================================
    # Generate Comparison GIF Animation
    # ==========================================================
    gif_filepath = os.path.join(images_dir, 'comparison_animation.gif')
    create_comparison_gif(
        ref_image_db,
        moving_images_db,
        x,
        z,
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


if __name__ == '__main__':
    main()
