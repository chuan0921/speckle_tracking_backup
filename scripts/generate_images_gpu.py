"""
Plane Wave Ultrasound Image Generation (GPU-accelerated version using CuPy)

Simulates plane wave ultrasound imaging with scatterer motion tracking.
Uses zipper array transducer to generate reference and moving frames
with RF data and envelope images.

Structure:
    - analyze_rf_spectrum: RF spectrum analysis
    - calculate_plane_wave_delays: Plane wave delay calculation
    - generate_plane_wave_image: Image generation (Born approximation)
    - main: Main simulation pipeline

Output:
    results/planewave_TIMESTAMP/
        images/: NPZ data
        metadata/: Parameter CSV
        figures/: Analysis plots

Usage:
    python generate_images_gpu.py [gpu_id]

    gpu_id: GPU device ID (default: 1)
    Example: python generate_images_gpu.py 1

Requirements:
    - CuPy (pip install cupy-cuda12x or appropriate CUDA version)
    - CUDA-capable GPU
"""

import os
import sys

if len(sys.argv) > 1:
    gpu_id = sys.argv[1]
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import cupy as cp
import numpy as np
from datetime import datetime

from zipper_structure import get_zipper_config, print_element_info, save_config_to_csv


def hilbert_gpu(x, axis=0):
    """
    Compute Hilbert transform using CuPy FFT

    Args:
        x: Input signal (CuPy array)
        axis: Axis along which to compute (default 0)

    Returns:
        Analytic signal (CuPy array)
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


def analyze_rf_spectrum(rf_data, z_grid, fx, c):
    """
    RF spectrum analysis: center frequency, bandwidth, axial resolution

    Args:
        rf_data: RF data (depth x lateral), CuPy array
        z_grid: Depth grid (mm), CuPy array
        fx: Theoretical center frequency (Hz)
        c: Speed of sound (m/s)

    Returns:
        dict: freq_axis(MHz), spectrum(dB), rf_aline, center_freq(MHz),
              bandwidth_6db(MHz), axial_resolution(mm)
    """
    center_x_idx = rf_data.shape[1] // 2
    window_width = 10
    start_idx = max(0, center_x_idx - window_width // 2)
    end_idx = min(rf_data.shape[1], center_x_idx + window_width // 2)
    rf_aline = cp.mean(rf_data[:, start_idx:end_idx], axis=1)

    dt = (z_grid[1] - z_grid[0]) * 1e-3 / c

    n_fft = len(rf_aline)
    fft_result = cp.fft.fft(rf_aline, n=n_fft)
    freq_axis = cp.fft.fftfreq(n_fft, d=dt)

    positive_freq_idx = freq_axis >= 0
    freq_axis_positive = freq_axis[positive_freq_idx]
    spectrum = cp.abs(fft_result[positive_freq_idx])

    spectrum_power = 20 * cp.log10(spectrum + 1e-10)
    spectrum_power = spectrum_power - cp.max(spectrum_power)

    peak_idx = cp.argmax(spectrum)
    center_freq_measured = freq_axis_positive[peak_idx]

    peak_power = spectrum_power[peak_idx]
    threshold_6db = peak_power - 6
    above_threshold = spectrum_power >= threshold_6db

    threshold_indices = cp.where(above_threshold)[0]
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


def calculate_plane_wave_delays(element_centers, angle_deg, c):
    """
    Calculate plane wave transmit delays

    Args:
        element_centers: Element center coordinates (N x 3), CuPy array
        angle_deg: Plane wave angle (degrees)
        c: Speed of sound (m/s)

    Returns:
        delays: Transmit delay for each element (s), CuPy array
    """
    angle_rad = cp.deg2rad(angle_deg)
    x_positions = element_centers[:, 0]
    x_ref = cp.mean(x_positions)
    delays = (x_positions - x_ref) * cp.sin(angle_rad) / c
    delays = delays - cp.min(delays)
    return delays


def generate_plane_wave_image(x_scatter, y_scatter, z_scatter, amplitudes, random_phases,
                              element_centers, element_indices, angle_deg, X, Z, fx, c,
                              sigma_x, sigma_z, sigma_y, p_comp, fractional_bandwidth=0.6, batch_size=500):
    """
    Plane wave image generation (Born approximation + dynamic RX focusing)
    Memory-efficient implementation with batch processing.

    Args:
        x_scatter, y_scatter, z_scatter: Scatterer coordinates (mm), CuPy arrays
        amplitudes: Scatterer strengths, CuPy array
        random_phases: Random phase for each scatterer (rad), CuPy array
        element_centers: Element center coordinates (N x 3, m), CuPy array
        element_indices: Indices of elements to use, CuPy array
        angle_deg: Plane wave angle (degrees)
        X, Z: Image space grid (mm), CuPy arrays
        fx: Center frequency (Hz)
        c: Speed of sound (m/s)
        sigma_x, sigma_z: PSF width (mm)
        sigma_y: Elevation width (mm)
        p_comp: Directivity parameter (0=omnidirectional, 1=focused)
        fractional_bandwidth: Fractional bandwidth (default 0.2 = 20%)
        batch_size: Number of scatterers to process at once

    Returns:
        composite_image: Composite image (complex), CuPy array
    """
    selected_centers = element_centers[element_indices]
    N_selected = len(element_indices)
    num_scatterers = len(x_scatter)

    bandwidth = fx * fractional_bandwidth
    sigma_t = 1 / (2 * cp.pi * bandwidth)

    tx_delays = calculate_plane_wave_delays(selected_centers, angle_deg, c)

    elem_pos_mm = selected_centers * 1e3
    elem_pos_bc = elem_pos_mm[:, cp.newaxis, :]

    scatter_pos = cp.stack([x_scatter, y_scatter, z_scatter], axis=1)

    r_tx_vec = scatter_pos[cp.newaxis, :, :] - elem_pos_bc
    r_tx = cp.linalg.norm(r_tx_vec, axis=2) * 1e-3
    tx_times = tx_delays[:, cp.newaxis] + r_tx / c

    r_norm = cp.linalg.norm(r_tx_vec, axis=2)
    r_norm_safe = cp.maximum(r_norm, 1e-10)
    directivity = (r_tx_vec[:, :, 2] / r_norm_safe) ** (2 * (1 - p_comp))
    directivity[r_norm < 1e-10] = 0

    elev_weight = cp.exp(-(y_scatter**2) / (2 * sigma_y**2))
    scatter_weight = amplitudes * elev_weight

    composite_image = cp.zeros(X.shape, dtype=complex)

    num_batches = (num_scatterers + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, num_scatterers)

        x_s_batch = x_scatter[start_idx:end_idx]
        z_s_batch = z_scatter[start_idx:end_idx]
        y_s_batch = y_scatter[start_idx:end_idx]
        weight_batch = scatter_weight[start_idx:end_idx]

        x_s_bc = x_s_batch[:, cp.newaxis, cp.newaxis]
        z_s_bc = z_s_batch[:, cp.newaxis, cp.newaxis]
        y_s_bc = y_s_batch[:, cp.newaxis, cp.newaxis]

        r_rx = cp.sqrt((X[cp.newaxis, :, :] - x_s_bc)**2 +
                       (Z[cp.newaxis, :, :] - z_s_bc)**2 + y_s_bc**2) * 1e-3
        rx_times = r_rx / c

        psf_weight = cp.exp(-(((X[cp.newaxis, :, :] - x_s_bc)**2)/(2*sigma_x**2) +
                             ((Z[cp.newaxis, :, :] - z_s_bc)**2)/(2*sigma_z**2)))

        batch_phases = random_phases[start_idx:end_idx, cp.newaxis, cp.newaxis]

        for idx in range(N_selected):
            total_time = tx_times[idx, start_idx:end_idx, cp.newaxis, cp.newaxis] + rx_times
            phase = 2 * cp.pi * fx * total_time

            t_center = cp.mean(total_time, axis=(1, 2), keepdims=True)
            gaussian_envelope = cp.exp(-((total_time - t_center)**2) / (2 * sigma_t**2))

            contrib = (weight_batch[:, cp.newaxis, cp.newaxis] *
                      directivity[idx, start_idx:end_idx, cp.newaxis, cp.newaxis] *
                      psf_weight * gaussian_envelope * cp.exp(1j * (phase + batch_phases)))

            composite_image += cp.sum(contrib, axis=0)

    return composite_image


def main():
    """
    Main simulation pipeline

    Pipeline:
        1. Initialize parameters and directories
        2. Load transducer configuration
        3. Generate scatterers (random positions and amplitudes)
        4. Calculate laminar flow velocity profile
        5. Generate reference frame (odd elements, compound angles)
        6. Generate moving frames (even elements, scatterers move over time)
        7. Convert to dB scale and save outputs
    """
    gpu_id = os.environ.get('CUDA_VISIBLE_DEVICES', 'Unknown')
    print(f'\nPlane Wave Image Generation (GPU {gpu_id})')
    print(f'Device: {cp.cuda.Device(0).compute_capability}')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_base = os.path.join('..', 'results', f'planewave_{timestamp}')
    images_dir = os.path.join(results_base, 'images')
    metadata_dir = os.path.join(results_base, 'metadata')
    figures_dir = os.path.join(results_base, 'figures')

    for directory in [images_dir, metadata_dir, figures_dir]:
        os.makedirs(directory, exist_ok=True)

    print(f'Results: {results_base}/')

    fx = 10e6
    c = 1540
    wavelength = c / fx
    PLANE_WAVE_ANGLES = [-5, +5, -4, +4, -3, +3, -2, +2, -1, +1, 0]
    PRF = 25.67e3
    f_number = 1.25
    fractional_bandwidth = 0.2

    lateral_resolution = wavelength * f_number * 1e3
    bandwidth = fx * fractional_bandwidth
    axial_resolution = c / (2 * bandwidth) * 1e3
    sigma_x_mm = lateral_resolution / 2.355
    sigma_z_mm = axial_resolution / 2.355

    x_size = 20
    z_size = 15
    dx = 0.05
    x = np.arange(-x_size/2, x_size/2 + dx, dx)
    z = np.arange(0, z_size + dx, dx)
    X_np, Z_np = np.meshgrid(x, z)

    X = cp.asarray(X_np)
    Z = cp.asarray(Z_np)
    x_cp = cp.asarray(x)
    z_cp = cp.asarray(z)

    vessel_cx = 0
    vessel_cz = z_size / 2
    R = 5
    Vmax = 10

    num_scatterers = 3000
    y_size = 5
    sigma_y = 2.5
    p_comp = 1
    dt = 1 / 200
    num_frames = 50
    num_iterations = 1

    print(f'Grid: {len(x)}x{len(z)}, fc={fx/1e6:.1f}MHz, {num_scatterers} scatterers, {num_frames} frames, {num_iterations} iterations')
    print(f'Lateral res: {lateral_resolution:.3f}mm (sigma={sigma_x_mm:.3f}mm), Axial res: {axial_resolution:.3f}mm (sigma={sigma_z_mm:.3f}mm)')

    config = get_zipper_config(mode='xz_velocity')
    print_element_info(config)

    element_centers_np = config['element_centers']
    element_centers = cp.asarray(element_centers_np)
    odd_idx = cp.asarray(config['odd_idx'])
    even_idx = cp.asarray(config['even_idx'])
    save_config_to_csv(config, os.path.join(metadata_dir, 'element_config.csv'))

    all_env_ref = []
    all_moving_envelopes = []
    all_rf_ref = []
    all_moving_rf = []
    first_iter_ref_db = None
    first_iter_moving_db = None

    for iteration in range(num_iterations):
        print(f'\n=== Iteration {iteration+1}/{num_iterations} ===')

        np.random.seed(42 + iteration)
        x_scatter = cp.asarray(x_size * np.random.rand(num_scatterers) - x_size/2)
        z_scatter = cp.asarray(z_size * np.random.rand(num_scatterers))
        y_scatter = cp.asarray(y_size * np.random.rand(num_scatterers) - y_size/2)

        scatterer_real = np.random.randn(num_scatterers)
        scatterer_imag = np.random.randn(num_scatterers)
        rayleigh_amplitude = np.sqrt(scatterer_real**2 + scatterer_imag**2)
        scale_factor = 1.15
        amplitudes = cp.asarray(rayleigh_amplitude * scale_factor)
        random_phases = cp.asarray(np.arctan2(scatterer_imag, scatterer_real))

        r = cp.sqrt((x_scatter - vessel_cx)**2 + (z_scatter - vessel_cz)**2)
        v_profile = Vmax * (1 - (r / R)**2)
        v_profile = cp.where(r > R, 0, v_profile)
        x_move_speed = v_profile * dt

        print('Generating reference frame...')

        angle_images_complex = []
        for angle in PLANE_WAVE_ANGLES:
            angle_img = generate_plane_wave_image(
                x_scatter, y_scatter, z_scatter, amplitudes, random_phases,
                element_centers, odd_idx, angle, X, Z, fx, c,
                sigma_x=sigma_x_mm, sigma_z=sigma_z_mm, sigma_y=sigma_y, p_comp=p_comp,
                fractional_bandwidth=fractional_bandwidth, batch_size=200
            )
            angle_images_complex.append(angle_img)

        composite_complex_ref = cp.sum(cp.stack(angle_images_complex), axis=0)
        rf_data_ref = cp.real(composite_complex_ref)
        env_ref = cp.abs(hilbert_gpu(rf_data_ref, axis=0))
        env_norm_ref = env_ref / cp.max(env_ref)
        print('Done')

        print(f'Generating {num_frames} moving frames...')

        moving_envelopes = []
        moving_rf_data = []

        for frame in range(num_frames):
            if frame >= 1:
                x_scatter = x_scatter + x_move_speed

            angle_images_frame_complex = []
            for angle in PLANE_WAVE_ANGLES:
                angle_img_frame = generate_plane_wave_image(
                    x_scatter, y_scatter, z_scatter, amplitudes, random_phases,
                    element_centers, even_idx, angle, X, Z, fx, c,
                    sigma_x=sigma_x_mm, sigma_z=sigma_z_mm, sigma_y=sigma_y, p_comp=p_comp,
                    fractional_bandwidth=fractional_bandwidth, batch_size=200
                )
                angle_images_frame_complex.append(angle_img_frame)

            composite_complex_frame = cp.sum(cp.stack(angle_images_frame_complex), axis=0)
            rf_frame = cp.real(composite_complex_frame)
            moving_rf_data.append(rf_frame)
            env_frame = cp.abs(hilbert_gpu(rf_frame, axis=0))
            env_norm_frame = env_frame / cp.max(env_frame)
            moving_envelopes.append(env_norm_frame)

            if (frame + 1) % 10 == 0:
                print(f'Frame {frame+1}/{num_frames}')

        moving_envelopes = cp.stack(moving_envelopes)
        moving_rf_data = cp.stack(moving_rf_data)
        print('Done')

        ref_image_db = cp.maximum(20*cp.log10(env_norm_ref + 1e-10), -30)
        moving_images_db = cp.maximum(20*cp.log10(moving_envelopes + 1e-10), -30)

        all_env_ref.append(env_norm_ref)
        all_moving_envelopes.append(moving_envelopes)
        all_rf_ref.append(rf_data_ref)
        all_moving_rf.append(moving_rf_data)

        if iteration == 0:
            first_iter_ref_db = ref_image_db.copy()
            first_iter_moving_db = moving_images_db.copy()

        cp.get_default_memory_pool().free_all_blocks()

    all_env_ref = cp.stack(all_env_ref)
    all_moving_envelopes = cp.stack(all_moving_envelopes)
    all_rf_ref = cp.stack(all_rf_ref)
    all_moving_rf = cp.stack(all_moving_rf)

    print('\nTransferring data from GPU to CPU...')
    all_env_ref_cpu = cp.asnumpy(all_env_ref)
    all_moving_envelopes_cpu = cp.asnumpy(all_moving_envelopes)
    all_rf_ref_cpu = cp.asnumpy(all_rf_ref)
    all_moving_rf_cpu = cp.asnumpy(all_moving_rf)
    first_iter_ref_db_cpu = cp.asnumpy(first_iter_ref_db)
    first_iter_moving_db_cpu = cp.asnumpy(first_iter_moving_db)
    amplitudes_cpu = cp.asnumpy(amplitudes)
    print('Done')

    from save_images import save_all_outputs

    save_all_outputs(
        results_base=results_base,
        images_dir=images_dir,
        metadata_dir=metadata_dir,
        figures_dir=figures_dir,
        all_env_ref=all_env_ref_cpu,
        all_moving_envelopes=all_moving_envelopes_cpu,
        all_rf_ref=all_rf_ref_cpu,
        all_moving_rf=all_moving_rf_cpu,
        ref_image_db=first_iter_ref_db_cpu,
        moving_images_db=first_iter_moving_db_cpu,
        x_grid=x,
        z_grid=z,
        amplitudes=amplitudes_cpu,
        rf_spectrum_result=None,
        vessel_cx=vessel_cx,
        vessel_cz=vessel_cz,
        R=R,
        Vmax=Vmax,
        dt=dt,
        num_frames=num_frames,
        wavelength=wavelength,
        config=config,
        fx=fx,
        c=c,
        num_scatterers=num_scatterers,
        x_size=x_size,
        z_size=z_size,
        dx=dx,
        sigma_y=sigma_y,
        p_comp=p_comp,
        PLANE_WAVE_ANGLES=PLANE_WAVE_ANGLES,
        num_iterations=num_iterations,
        PRF=PRF,
        f_number=f_number
    )


if __name__ == '__main__':
    main()
