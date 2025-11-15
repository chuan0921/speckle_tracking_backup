"""
CPWC Ultrasound Imaging with L14-5w/60 Linear Array (GPU-accelerated)

Coherent Plane Wave Compounding with Delay-and-Sum beamforming.
11-angle transmission sequence for high-quality B-mode imaging.

Structure:
    - calculate_delays: TX/RX delay calculation
    - das_beamforming: Delay-and-Sum beamforming
    - cpwc_imaging: Multi-angle coherent compounding
    - main: Simulation pipeline

Output:
    results/linear_cpwc_TIMESTAMP/
        images/: NPZ data (RF, IQ, B-mode)
        metadata/: CSV parameters
        figures/: Analysis plots

Usage:
    python linear_generate_img_gpu.py [gpu_id]

    gpu_id: GPU device ID (default: 0)
"""

import os
import sys

if len(sys.argv) > 1:
    gpu_id = sys.argv[1]
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import cupy as cp
import numpy as np
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt

from L14_structure import L14_5w60_Transducer


def hilbert_gpu(x, axis=0):
    """
    Hilbert transform (CuPy FFT)

    Args:
        x: Input signal
        axis: Transform axis

    Returns:
        Analytic signal (complex)
    """
    N = x.shape[axis]
    Xf = cp.fft.fft(x, axis=axis)
    h = cp.zeros(N)
    if N % 2 == 0:
        h[0] = h[N // 2] = 1
        h[1:N // 2] = 2
    else:
        h[0] = 1
        h[1:(N + 1) // 2] = 2

    if x.ndim > 1:
        ind = [cp.newaxis] * x.ndim
        ind[axis] = slice(None)
        h = h[tuple(ind)]

    return cp.fft.ifft(Xf * h, axis=axis)


def bandpass_filter_gpu(signal, fc, f_low, f_high, fs, axis=0):
    """
    Butterworth 帶通濾波器 (GPU)

    Args:
        signal: 輸入訊號
        fc: 中心頻率 (Hz)
        f_low: 低頻截止 (Hz)
        f_high: 高頻截止 (Hz)
        fs: 採樣頻率 (Hz)
        axis: 處理軸

    Returns:
        濾波後訊號
    """
    N = signal.shape[axis]
    freq = cp.fft.fftfreq(N, d=1/fs)

    # Butterworth 4階帶通濾波器
    H = cp.zeros(N, dtype=cp.float32)
    freq_abs = cp.abs(freq)

    # 帶通響應
    mask = (freq_abs >= f_low) & (freq_abs <= f_high)
    H[mask] = 1.0

    # 平滑過渡（避免尖銳截止）
    transition_width = (f_high - f_low) * 0.1
    lower_transition = (freq_abs >= f_low - transition_width) & (freq_abs < f_low)
    upper_transition = (freq_abs > f_high) & (freq_abs <= f_high + transition_width)

    H[lower_transition] = 0.5 * (1 + cp.cos(cp.pi * (f_low - freq_abs[lower_transition]) / transition_width))
    H[upper_transition] = 0.5 * (1 + cp.cos(cp.pi * (freq_abs[upper_transition] - f_high) / transition_width))

    # FFT 濾波
    if axis != 0:
        signal = cp.moveaxis(signal, axis, 0)

    Xf = cp.fft.fft(signal, axis=0)
    if signal.ndim > 1:
        H = H[:, cp.newaxis]
    Xf_filtered = Xf * H
    signal_filtered = cp.real(cp.fft.ifft(Xf_filtered, axis=0))

    if axis != 0:
        signal_filtered = cp.moveaxis(signal_filtered, 0, axis)

    return signal_filtered


def generate_scatterers(x_range, z_range, num_scatterers, seed=42):
    """
    Generate random Rayleigh-distributed scatterers

    Args:
        x_range: Lateral range (mm), [x_min, x_max]
        z_range: Depth range (mm), [z_min, z_max]
        num_scatterers: Number of scatterers
        seed: Random seed

    Returns:
        x_scatter, z_scatter: Scatterer coordinates (mm)
        amplitudes: Rayleigh amplitudes
        random_phases: Random phases (rad)
    """
    np.random.seed(seed)

    x_scatter = cp.asarray(np.random.uniform(x_range[0], x_range[1], num_scatterers))
    z_scatter = cp.asarray(np.random.uniform(z_range[0], z_range[1], num_scatterers))

    # Rayleigh distribution
    scatterer_real = np.random.randn(num_scatterers)
    scatterer_imag = np.random.randn(num_scatterers)
    amplitudes = cp.asarray(np.sqrt(scatterer_real**2 + scatterer_imag**2))
    random_phases = cp.asarray(np.arctan2(scatterer_imag, scatterer_real))

    return x_scatter, z_scatter, amplitudes, random_phases


def calculate_plane_wave_delays(element_positions, angle_deg, c):
    """Calculate TX delays for plane wave"""
    angle_rad = cp.deg2rad(angle_deg)
    x_ref = cp.mean(element_positions)
    delays = (element_positions - x_ref) * cp.sin(angle_rad) / c
    delays = delays - cp.min(delays)
    return delays


def das_image_formation(x_scatter, z_scatter, amplitudes, random_phases,
                       element_positions, angle_deg, X, Z, c, fc,
                       sigma_x=0.3, sigma_z=0.15, fractional_bandwidth=0.6, batch_size=200):
    """
    CPWC DAS image formation (TX plane wave + RX dynamic focusing)

    Args:
        x_scatter, z_scatter: Scatterer coordinates (mm)
        amplitudes: Scatterer strengths
        random_phases: Random phases (rad)
        element_positions: Element x-positions (m)
        angle_deg: Plane wave angle (degrees)
        X, Z: Image grid (mm)
        c: Speed of sound (m/s)
        fc: Center frequency (Hz)
        sigma_x, sigma_z: PSF width (mm)
        fractional_bandwidth: Fractional bandwidth
        batch_size: Batch size

    Returns:
        composite_image: Complex image
    """
    N_elem = len(element_positions)
    num_scatterers = len(x_scatter)

    # 計算脈衝參數
    bandwidth = fc * fractional_bandwidth
    pulse_length = 2.5 / bandwidth

    # TX delays for plane wave
    tx_delays = calculate_plane_wave_delays(element_positions, angle_deg, c)

    # Convert element positions to mm for distance calculation
    elem_x_mm = element_positions * 1e3  # shape: (N_elem,)

    # Pre-compute TX times: element -> scatterer
    # Broadcasting: (N_elem, 1) - (1, N_scatter)
    dx_tx = x_scatter[cp.newaxis, :] - elem_x_mm[:, cp.newaxis]
    dz_tx = z_scatter[cp.newaxis, :]  # elements at z=0
    r_tx = cp.sqrt(dx_tx**2 + dz_tx**2) * 1e-3  # convert to meters
    tx_times = tx_delays[:, cp.newaxis] + r_tx / c  # shape: (N_elem, N_scatter)

    composite_image = cp.zeros(X.shape, dtype=cp.complex64)

    num_batches = (num_scatterers + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, num_scatterers)

        # Batch data
        x_s_batch = x_scatter[start_idx:end_idx]
        z_s_batch = z_scatter[start_idx:end_idx]
        amp_batch = amplitudes[start_idx:end_idx]
        phase_batch = random_phases[start_idx:end_idx]

        # Broadcasting for image grid: (N_batch, N_depth, N_lateral)
        x_s_bc = x_s_batch[:, cp.newaxis, cp.newaxis]
        z_s_bc = z_s_batch[:, cp.newaxis, cp.newaxis]

        # RX: scatterer -> image point
        dx_rx = X[cp.newaxis, :, :] - x_s_bc
        dz_rx = Z[cp.newaxis, :, :] - z_s_bc
        r_rx = cp.sqrt(dx_rx**2 + dz_rx**2) * 1e-3  # to meters
        rx_times = r_rx / c  # shape: (N_batch, N_depth, N_lateral)

        # PSF weighting (spatial Gaussian)
        psf_weight = cp.exp(-(dx_rx**2 / (2 * sigma_x**2) + dz_rx**2 / (2 * sigma_z**2)))

        # Broadcast phases
        phase_bc = phase_batch[:, cp.newaxis, cp.newaxis]

        # DAS: sum over all elements
        for elem_idx in range(N_elem):
            # Total propagation time: TX + RX
            # shape: (N_batch,) -> (N_batch, N_depth, N_lateral)
            tx_time_elem = tx_times[elem_idx, start_idx:end_idx][:, cp.newaxis, cp.newaxis]
            total_time = tx_time_elem + rx_times

            # Phase
            phase = 2 * cp.pi * fc * total_time

            # Hanning 窗包絡（時域脈衝）
            hanning_envelope = cp.where(
                total_time < pulse_length,
                0.5 * (1 - cp.cos(2 * cp.pi * total_time / pulse_length)),
                0.0
            )

            # Contribution from this element
            contrib = (amp_batch[:, cp.newaxis, cp.newaxis] *
                      psf_weight * hanning_envelope *
                      cp.exp(1j * (phase + phase_bc)))

            # Accumulate
            composite_image += cp.sum(contrib, axis=0)

    return composite_image


def cpwc_imaging(x_scatter, z_scatter, amplitudes, random_phases,
                element_positions, angles, X, Z, c, fc):
    """
    CPWC imaging with DAS (TX plane wave + RX dynamic focusing)

    Args:
        x_scatter, z_scatter: Scatterer coordinates (mm)
        amplitudes: Scatterer strengths
        random_phases: Random phases (rad)
        element_positions: Element x-positions (m)
        angles: Plane wave angles (degrees), list
        X, Z: Image grid (mm)
        c: Speed of sound (m/s)
        fc: Center frequency (Hz)

    Returns:
        rf_compounded: Compounded RF image (complex)
        iq_data: IQ data (complex, same as rf_compounded)
        bmode: B-mode image (dB)
        all_bmode_images: List of B-mode images for each angle
    """
    rf_images = []
    all_bmode_images = []

    # Calculate wavelength for PSF
    wavelength = c / fc * 1e3
    f_number = 1.25
    lateral_resolution = wavelength * f_number
    fractional_bandwidth = 0.6
    bandwidth = fc * fractional_bandwidth
    axial_resolution = c / (2 * bandwidth) * 1e3
    sigma_x = lateral_resolution / 2.355
    sigma_z = axial_resolution / 2.355

    print(f'CPWC: {len(angles)} angles')

    for idx, angle in enumerate(angles):
        # DAS image formation returns complex image
        complex_image = das_image_formation(
            x_scatter, z_scatter, amplitudes, random_phases,
            element_positions, angle, X, Z, c, fc,
            sigma_x=sigma_x, sigma_z=sigma_z,
            fractional_bandwidth=fractional_bandwidth, batch_size=200
        )

        # 取實部作為 RF 訊號
        rf_image = cp.real(complex_image)
        rf_images.append(rf_image)

        # Individual angle B-mode (需要先做 Hilbert 轉換)
        iq_single = hilbert_gpu(rf_image, axis=0)
        env_single = cp.abs(iq_single)
        bmode_single = 20 * cp.log10(env_single / cp.max(env_single) + 1e-10)
        bmode_single = cp.maximum(bmode_single, -60)
        all_bmode_images.append(bmode_single)

        if (idx + 1) % 3 == 0 or (idx + 1) == len(angles):
            print(f'  Angle {idx+1}/{len(angles)}: {angle:+.0f}deg')

    # Coherent compounding (在實數 RF 域平均)
    rf_compounded = cp.mean(cp.stack(rf_images), axis=0)

    print(f'\nRF range (before filter): {cp.min(rf_compounded):.2e} to {cp.max(rf_compounded):.2e}')

    # 帶通濾波
    from L14_structure import L14_5w60_Transducer
    transducer_temp = L14_5w60_Transducer(verbose=False)
    fs = transducer_temp.specs.sampling_freq
    f_low = transducer_temp.specs.freq_range[0]
    f_high = transducer_temp.specs.freq_range[1]

    rf_compounded = bandpass_filter_gpu(rf_compounded, fc, f_low, f_high, fs, axis=0)

    print(f'RF range (after filter): {cp.min(rf_compounded):.2e} to {cp.max(rf_compounded):.2e}')

    # IQ data (Hilbert 轉換)
    iq_data = hilbert_gpu(rf_compounded, axis=0)

    print(f'IQ range: {cp.min(cp.abs(iq_data)):.2e} to {cp.max(cp.abs(iq_data)):.2e}')

    # B-mode (log-compressed envelope)
    envelope = cp.abs(iq_data)
    bmode = 20 * cp.log10(envelope / cp.max(envelope) + 1e-10)
    bmode = cp.maximum(bmode, -60)

    print(f'B-mode range: {cp.min(bmode):.1f} to {cp.max(bmode):.1f} dB')

    return rf_compounded, iq_data, bmode, all_bmode_images


def save_results(results_dir, rf_data, iq_data, bmode, x_grid, z_grid,
                transducer, angles, num_scatterers, fc, c,
                all_bmode_images=None):
    """
    Save all results to NPZ and CSV

    Args:
        results_dir: Base directory
        rf_data: RF image (CuPy array)
        iq_data: IQ data (CuPy array)
        bmode: B-mode image (CuPy array)
        x_grid: Lateral axis (mm)
        z_grid: Depth axis (mm)
        transducer: Transducer object
        angles: Plane wave angles
        num_scatterers: Number of scatterers
        fc: Center frequency
        c: Sound speed
        all_bmode_images: List of B-mode images for each angle (optional)
    """
    images_dir = os.path.join(results_dir, 'images')
    metadata_dir = os.path.join(results_dir, 'metadata')
    figures_dir = os.path.join(results_dir, 'figures')

    for d in [images_dir, metadata_dir, figures_dir]:
        os.makedirs(d, exist_ok=True)

    # Transfer to CPU
    print('\nTransferring GPU -> CPU...')
    rf_cpu = cp.asnumpy(rf_data)
    iq_cpu = cp.asnumpy(iq_data)
    bmode_cpu = cp.asnumpy(bmode)

    # Save NPZ
    print('Saving NPZ...')
    npz_path = os.path.join(images_dir, 'simulation_data.npz')
    np.savez_compressed(
        npz_path,
        rf_data=rf_cpu,
        iq_data=iq_cpu,
        bmode=bmode_cpu,
        x_grid=x_grid,
        z_grid=z_grid,
        angles=angles
    )

    # Save transducer config CSV
    print('Saving transducer config...')
    transducer_df = pd.DataFrame({
        'Parameter': ['model', 'num_elements', 'center_freq_MHz', 'aperture_mm',
                     'pitch_mm', 'element_width_mm', 'imaging_depth_mm', 'sound_speed_m/s'],
        'Value': [transducer.specs.model, transducer.specs.num_elements,
                 transducer.specs.center_freq/1e6, transducer.specs.aperture_width*1e3,
                 transducer.element_pitch*1e3, transducer.element_width*1e3,
                 transducer.specs.imaging_depth*1e3, c]
    })
    transducer_df.to_csv(os.path.join(metadata_dir, 'transducer_config.csv'), index=False)

    # Save simulation params CSV
    print('Saving simulation params...')
    params_df = pd.DataFrame({
        'Parameter': ['center_freq_Hz', 'sound_speed_m/s',
                     'num_angles', 'angle_sequence', 'num_scatterers',
                     'lateral_range_mm', 'depth_range_mm', 'image_size'],
        'Value': [fc, c, len(angles), str(angles), num_scatterers,
                 f'{x_grid[0]:.1f} to {x_grid[-1]:.1f}',
                 f'{z_grid[0]:.1f} to {z_grid[-1]:.1f}',
                 f'{len(z_grid)}x{len(x_grid)}']
    })
    params_df.to_csv(os.path.join(metadata_dir, 'simulation_params.csv'), index=False)

    # Save imaging quality metrics CSV
    print('Saving quality metrics...')
    snr = 10 * np.log10(np.mean(bmode_cpu**2) / np.var(bmode_cpu))
    contrast = np.max(bmode_cpu) - np.min(bmode_cpu)
    quality_df = pd.DataFrame({
        'Metric': ['SNR_dB', 'Dynamic_Range_dB', 'Max_Intensity_dB', 'Min_Intensity_dB'],
        'Value': [snr, contrast, np.max(bmode_cpu), np.min(bmode_cpu)]
    })
    quality_df.to_csv(os.path.join(metadata_dir, 'imaging_quality.csv'), index=False)

    # Plot B-mode image
    print('Generating figures...')
    _, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(bmode_cpu, cmap='gray', aspect='auto',
                   extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                   vmin=-60, vmax=0)
    ax.set_xlabel('Lateral (mm)', fontsize=12)
    ax.set_ylabel('Depth (mm)', fontsize=12)
    ax.set_title(f'CPWC B-mode Image ({len(angles)} angles)', fontsize=14, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Intensity (dB)', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'bmode_image.png'), dpi=150)
    plt.close()

    # Plot RF spectrum
    print('RF spectrum...')
    center_line = rf_cpu[:, rf_cpu.shape[1]//2]
    freq = np.fft.fftfreq(len(center_line), d=1/transducer.specs.sampling_freq)
    spectrum = np.abs(np.fft.fft(center_line))
    positive_freq_idx = freq > 0

    _, ax = plt.subplots(figsize=(10, 6))
    ax.plot(freq[positive_freq_idx]/1e6, 20*np.log10(spectrum[positive_freq_idx]/np.max(spectrum[positive_freq_idx])), 'b-', linewidth=2)
    ax.axvline(x=fc/1e6, color='r', linestyle='--', label=f'fc={fc/1e6:.1f} MHz')
    ax.set_xlabel('Frequency (MHz)', fontsize=12)
    ax.set_ylabel('Magnitude (dB)', fontsize=12)
    ax.set_title('RF Signal Spectrum (Center Line)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim(0, 20)
    ax.set_ylim(-60, 5)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'rf_spectrum.png'), dpi=150)
    plt.close()

    # Plot beam pattern
    print('Beam pattern...')
    _, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    for i, angle in enumerate(angles):
        if all_bmode_images is not None and i < len(all_bmode_images):
            bmode_single_cpu = cp.asnumpy(all_bmode_images[i])
            im = axes[i].imshow(bmode_single_cpu, cmap='gray', aspect='auto',
                               extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                               vmin=-60, vmax=0)
            axes[i].set_xlabel('Lateral (mm)', fontsize=10)
            axes[i].set_ylabel('Depth (mm)', fontsize=10)
            axes[i].set_title(f'{angle:+.0f}°', fontsize=12, fontweight='bold')

    axes[-1].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'beam_pattern.png'), dpi=150)
    plt.close()


    # Plot angle comparison (single angle vs compounded)
    if all_bmode_images is not None and len(all_bmode_images) > 0:
        print('Angle comparison...')

        # Show 3 single angles + compounded
        _, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        # Select representative angles: first, middle, last, and 0 degree
        angle_indices = [0, len(angles)//2, -1]

        for i, idx in enumerate(angle_indices):
            bmode_single_cpu = cp.asnumpy(all_bmode_images[idx])
            im = axes[i].imshow(bmode_single_cpu, cmap='gray', aspect='auto',
                               extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                               vmin=-60, vmax=0)
            axes[i].set_xlabel('Lateral (mm)', fontsize=11)
            axes[i].set_ylabel('Depth (mm)', fontsize=11)
            axes[i].set_title(f'Single Angle: {angles[idx]:+.0f}°', fontsize=13, fontweight='bold')
            plt.colorbar(im, ax=axes[i], label='dB')

        # Compounded image
        bmode_cpu_local = cp.asnumpy(bmode)
        im = axes[3].imshow(bmode_cpu_local, cmap='gray', aspect='auto',
                           extent=[x_grid[0], x_grid[-1], z_grid[-1], z_grid[0]],
                           vmin=-60, vmax=0)
        axes[3].set_xlabel('Lateral (mm)', fontsize=11)
        axes[3].set_ylabel('Depth (mm)', fontsize=11)
        axes[3].set_title(f'Compounded ({len(angles)} angles)', fontsize=13, fontweight='bold')
        plt.colorbar(im, ax=axes[3], label='dB')

        # Hide unused subplots
        for i in range(4, 6):
            axes[i].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'angle_comparison.png'), dpi=150)
        plt.close()

    print('\n' + '='*70)
    print('COMPLETE')
    print('='*70)
    print(f'Results: {results_dir}/')
    print(f'  Images: simulation_data.npz')
    print(f'  Metadata: transducer_config.csv, simulation_params.csv, imaging_quality.csv')
    print(f'  Figures: bmode_image.png, rf_spectrum.png, beam_pattern.png, angle_comparison.png')
    print('='*70 + '\n')


def main():
    """
    Main CPWC imaging pipeline

    Pipeline:
        1. Initialize L14-5w/60 transducer
        2. Generate random scatterers
        3. Multi-angle CPWC imaging
        4. Save RF/IQ/B-mode data
    """
    gpu_id = os.environ.get('CUDA_VISIBLE_DEVICES', 'Unknown')
    print(f'\nCPWC Imaging - L14-5w/60 Linear Array (GPU {gpu_id})')
    print(f'Device: {cp.cuda.Device(0).compute_capability}')

    # Create results directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = os.path.join('..', 'results', f'linear_cpwc_{timestamp}')
    print(f'Results: {results_dir}/')

    # Initialize transducer
    print('\n--- Transducer Setup ---')
    transducer = L14_5w60_Transducer(verbose=False)
    transducer.print_summary()

    # Parameters
    c = transducer.specs.sound_speed
    fc = transducer.specs.center_freq
    element_positions_mm = transducer.element_positions
    element_positions_m = cp.asarray(element_positions_mm * 1e-3)

    # CPWC angles (11 angles: -5 to +5 degrees)
    angles = [-5, +5, -4, +4, -3, +3, -2, +2, -1, +1, 0]

    # Image grid
    lateral_range_mm = [-20, 20]
    depth_range_mm = [0, 30]
    dx = 0.1
    dz = 0.1

    x_grid = np.arange(lateral_range_mm[0], lateral_range_mm[1] + dx, dx)
    z_grid = np.arange(depth_range_mm[0], depth_range_mm[1] + dz, dz)
    X_np, Z_np = np.meshgrid(x_grid, z_grid)
    X = cp.asarray(X_np)
    Z = cp.asarray(Z_np)

    # Scatterers
    num_scatterers = 5000
    print(f'\n--- Scatterer Generation ---')
    print(f'Number: {num_scatterers}')
    x_scatter, z_scatter, amplitudes, random_phases = generate_scatterers(
        lateral_range_mm, depth_range_mm, num_scatterers
    )
    print('Done')

    print(f'\n--- Imaging Parameters ---')
    print(f'fc: {fc/1e6:.1f} MHz')
    print(f'Grid: {len(z_grid)}x{len(x_grid)} ({dx:.2f}mm resolution)')
    print(f'Angles: {angles}')

    # CPWC imaging
    print(f'\n--- CPWC Imaging ---')
    rf_data, iq_data, bmode, all_bmode_images = cpwc_imaging(
        x_scatter, z_scatter, amplitudes, random_phases,
        element_positions_m, angles, X, Z, c, fc
    )
    print('Done')

    # Save results
    print(f'\n--- Saving Results ---')
    save_results(results_dir, rf_data, iq_data, bmode, x_grid, z_grid,
                transducer, angles, num_scatterers, fc, c,
                all_bmode_images)


if __name__ == '__main__':
    main()
