"""
Plane Wave Ultrasound Image Generation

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

Usage: python generate_images.py
"""

import numpy as np
from scipy.signal import hilbert
import os
from datetime import datetime

from zipper_structure import get_zipper_config, print_element_info, save_config_to_csv


def analyze_rf_spectrum(rf_data, z_grid, fx, c):
    """
    RF spectrum analysis: center frequency, bandwidth, axial resolution

    Args:
        rf_data: RF data (depth x lateral)
        z_grid: Depth grid (mm)
        fx: Theoretical center frequency (Hz)
        c: Speed of sound (m/s)

    Returns:
        dict: freq_axis(MHz), spectrum(dB), rf_aline, center_freq(MHz),
              bandwidth_6db(MHz), axial_resolution(mm)
    """
    # Average central 10 A-lines to reduce noise
    center_x_idx = rf_data.shape[1] // 2
    window_width = 10
    start_idx = max(0, center_x_idx - window_width // 2)
    end_idx = min(rf_data.shape[1], center_x_idx + window_width // 2)
    rf_aline = np.mean(rf_data[:, start_idx:end_idx], axis=1)

    # Calculate temporal sampling interval (z_grid in mm)
    dt = (z_grid[1] - z_grid[0]) * 1e-3 / c

    # FFT to compute spectrum
    n_fft = len(rf_aline)
    fft_result = np.fft.fft(rf_aline, n=n_fft)
    freq_axis = np.fft.fftfreq(n_fft, d=dt)

    # Keep only positive frequencies
    positive_freq_idx = freq_axis >= 0
    freq_axis_positive = freq_axis[positive_freq_idx]
    spectrum = np.abs(fft_result[positive_freq_idx])

    # Convert to dB and normalize
    spectrum_power = 20 * np.log10(spectrum + 1e-10)
    spectrum_power = spectrum_power - np.max(spectrum_power)

    # Find center frequency (peak)
    peak_idx = np.argmax(spectrum)
    center_freq_measured = freq_axis_positive[peak_idx]

    # Calculate -6dB bandwidth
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

    # Calculate axial resolution (λ/2)
    wavelength = c / center_freq_measured
    axial_resolution = (wavelength / 2) * 1000

    # Convert to MHz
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
        element_centers: Element center coordinates (N x 3)
        angle_deg: Plane wave angle (degrees)
        c: Speed of sound (m/s)

    Returns:
        delays: Transmit delay for each element (s)
    """
    angle_rad = np.deg2rad(angle_deg)
    x_positions = element_centers[:, 0]
    x_ref = np.mean(x_positions)  # Reference point at array center
    # Calculate relative delays to tilt wavefront
    delays = (x_positions - x_ref) * np.sin(angle_rad) / c
    delays = delays - np.min(delays)  # Normalize to non-negative
    return delays


def generate_plane_wave_image(x_scatter, y_scatter, z_scatter, amplitudes,
                              element_centers, element_indices, angle_deg, X, Z, fx, c,
                              sigma_x, sigma_z, sigma_y, p_comp):
    """
    Plane wave image generation (Born approximation + dynamic RX focusing)
    Fully vectorized implementation using NumPy broadcasting.

    Args:
        x_scatter, y_scatter, z_scatter: Scatterer coordinates (mm)
        amplitudes: Scatterer strengths
        element_centers: Element center coordinates (N x 3, m)
        element_indices: Indices of elements to use
        angle_deg: Plane wave angle (degrees)
        X, Z: Image space grid (mm)
        fx: Center frequency (Hz)
        c: Speed of sound (m/s)
        sigma_x, sigma_z: PSF width (mm)
        sigma_y: Elevation width (mm)
        p_comp: Directivity parameter (0=omnidirectional, 1=focused)

    Returns:
        composite_image: Composite image (real)
    """
    selected_centers = element_centers[element_indices]  # (N_selected, 3)
    N_selected = len(element_indices)
    num_scatterers = len(x_scatter)

    tx_delays = calculate_plane_wave_delays(selected_centers, angle_deg, c)  # (N_selected,)

    # Convert element positions from m to mm, shape: (N_selected, 3)
    elem_pos_mm = selected_centers * 1e3

    # Reshape for broadcasting: (N_selected, 1, 3)
    elem_pos_bc = elem_pos_mm[:, np.newaxis, :]

    # Scatterer positions: (num_scatterers, 3)
    scatter_pos = np.stack([x_scatter, y_scatter, z_scatter], axis=1)

    # TX path distances: element -> scatterer
    # Broadcasting: (N_selected, 1, 3) - (num_scatterers, 3) -> (N_selected, num_scatterers, 3)
    r_tx_vec = scatter_pos[np.newaxis, :, :] - elem_pos_bc
    r_tx = np.linalg.norm(r_tx_vec, axis=2) * 1e-3  # (N_selected, num_scatterers), convert to m

    # TX times: (N_selected, num_scatterers)
    tx_times = tx_delays[:, np.newaxis] + r_tx / c

    # Directivity calculation (vectorized)
    # r_norm: (N_selected, num_scatterers)
    r_norm = np.linalg.norm(r_tx_vec, axis=2)
    # Avoid division by zero
    r_norm_safe = np.maximum(r_norm, 1e-10)
    # r_vec[2] is z-component: (N_selected, num_scatterers)
    directivity = (r_tx_vec[:, :, 2] / r_norm_safe) ** (2 * (1 - p_comp))
    directivity[r_norm < 1e-10] = 0

    # Elevation weight: (num_scatterers,)
    elev_weight = np.exp(-(y_scatter**2) / (2 * sigma_y**2))

    # RX path: scatterer -> image points
    # X, Z shape: (nz, nx)
    # Need to broadcast over scatterers
    nz, nx = X.shape

    # Reshape image grids for broadcasting: (1, nz, nx)
    X_bc = X[np.newaxis, :, :]
    Z_bc = Z[np.newaxis, :, :]

    # Scatterer positions for broadcasting: (num_scatterers, 1, 1)
    x_s_bc = x_scatter[:, np.newaxis, np.newaxis]
    z_s_bc = z_scatter[:, np.newaxis, np.newaxis]
    y_s_bc = y_scatter[:, np.newaxis, np.newaxis]

    # RX distances: (num_scatterers, nz, nx)
    r_rx = np.sqrt((X_bc - x_s_bc)**2 + (Z_bc - z_s_bc)**2 + y_s_bc**2) * 1e-3
    rx_times = r_rx / c  # (num_scatterers, nz, nx)

    # PSF weights: (num_scatterers, nz, nx)
    psf_weight = np.exp(-(((X_bc - x_s_bc)**2)/(2*sigma_x**2) +
                         ((Z_bc - z_s_bc)**2)/(2*sigma_z**2)))

    # Combine weights: amplitudes * elev_weight
    # Shape: (num_scatterers,)
    scatter_weight = amplitudes * elev_weight

    # Now compute element images
    # For each element, sum over scatterers
    composite_image = np.zeros(X.shape, dtype=complex)

    for idx in range(N_selected):
        # Total time for this element: (num_scatterers, nz, nx)
        # tx_times[idx]: (num_scatterers,) -> broadcast to (num_scatterers, 1, 1)
        total_time = tx_times[idx, :, np.newaxis, np.newaxis] + rx_times

        # Phase: (num_scatterers, nz, nx)
        phase = 2 * np.pi * fx * total_time

        # Element image contribution from all scatterers
        # directivity[idx]: (num_scatterers,) -> (num_scatterers, 1, 1)
        # scatter_weight: (num_scatterers,) -> (num_scatterers, 1, 1)
        # psf_weight: (num_scatterers, nz, nx)
        contrib = (scatter_weight[:, np.newaxis, np.newaxis] *
                  directivity[idx, :, np.newaxis, np.newaxis] *
                  psf_weight * np.exp(1j * phase))

        # Sum over scatterers: (nz, nx)
        composite_image += np.sum(contrib, axis=0)

    return np.real(composite_image)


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
    print('\nPlane Wave Image Generation')

    # Create output directories
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_base = os.path.join('..', 'results', f'planewave_{timestamp}')
    images_dir = os.path.join(results_base, 'images')
    metadata_dir = os.path.join(results_base, 'metadata')
    figures_dir = os.path.join(results_base, 'figures')

    for directory in [images_dir, metadata_dir, figures_dir]:
        os.makedirs(directory, exist_ok=True)

    print(f'Results: {results_base}/')

    # Ultrasound parameters
    fx = 5e6  # Center frequency 5 MHz
    c = 1540  # Speed of sound m/s
    wavelength = c / fx
    PLANE_WAVE_ANGLES = [-15, 0, 15]  # Compound angles

    # Image grid (units: mm)
    x_size = 10
    z_size = 13
    dx = 0.02  # Spatial resolution
    x = np.arange(-x_size/2, x_size/2 + dx, dx)
    z = np.arange(0, z_size + dx, dx)
    X, Z = np.meshgrid(x, z)

    # Vessel parameters (laminar flow simulation)
    vessel_cx = 0
    vessel_cz = z_size / 2
    R = 5  # Vessel radius mm
    Vmax = 10  # Maximum velocity mm/s

    # Simulation parameters
    num_scatterers = 3000
    y_size = 5  # Elevation range mm
    sigma_y = 0.3  # Elevation weight width
    p_comp = 1  # Directivity parameter
    dt = 1 / 100  # Time interval s
    num_frames = 50
    num_iterations = 10  # Number of iterations for averaging

    print(f'Grid: {len(x)}x{len(z)}, fc={fx/1e6:.1f}MHz, {num_scatterers} scatterers, {num_frames} frames, {num_iterations} iterations')

    # Load zipper array configuration
    config = get_zipper_config(mode='xz_velocity')
    print_element_info(config)

    element_centers = config['element_centers']
    odd_idx = config['odd_idx']  # For reference frame
    even_idx = config['even_idx']  # For moving frames
    save_config_to_csv(config, os.path.join(metadata_dir, 'element_config.csv'))

    # Initialize accumulators for averaging across iterations
    env_ref_sum = None
    moving_envelopes_sum = None
    rf_ref_sum = None
    moving_rf_sum = None
    first_iter_ref_db = None
    first_iter_moving_db = None

    # Iteration loop
    for iteration in range(num_iterations):
        print(f'\n=== Iteration {iteration+1}/{num_iterations} ===')

        # Generate scatterers (different seed for each iteration)
        np.random.seed(42 + iteration)
        x_scatter = x_size * np.random.rand(num_scatterers) - x_size/2
        z_scatter = z_size * np.random.rand(num_scatterers)
        y_scatter = y_size * np.random.rand(num_scatterers) - y_size/2
        amplitudes = np.random.randn(num_scatterers) * (1 + 0.5*np.random.rand(num_scatterers))

        # Calculate laminar flow velocity profile (parabolic)
        r = np.sqrt((x_scatter - vessel_cx)**2 + (z_scatter - vessel_cz)**2)
        v_profile = Vmax * (1 - (r / R)**2)  # Laminar velocity profile
        v_profile[r > R] = 0  # Zero velocity outside vessel
        x_move_speed = v_profile * dt  # Movement per frame (mm)

        # Generate reference frame (using odd elements)
        print('Generating reference frame...')

        angle_images = []
        for angle in PLANE_WAVE_ANGLES:
            angle_img = generate_plane_wave_image(
                x_scatter, y_scatter, z_scatter, amplitudes,
                element_centers, odd_idx, angle, X, Z, fx, c,
                sigma_x=0.8, sigma_z=0.8, sigma_y=sigma_y, p_comp=p_comp
            )
            angle_images.append(angle_img)

        # Compound image (average multiple angles)
        composite_image_ref = np.mean(angle_images, axis=0)
        rf_data_ref = composite_image_ref.copy()
        # Hilbert transform to get envelope
        env_ref = np.abs(hilbert(composite_image_ref, axis=0))
        env_norm_ref = env_ref / np.max(env_ref)
        print('Done')

        # Generate moving frames (using even elements)
        print(f'Generating {num_frames} moving frames...')

        moving_envelopes = []
        moving_rf_data = []

        for frame in range(num_frames):
            # Move scatterers starting from frame 1
            if frame >= 1:
                x_scatter = x_scatter + x_move_speed

            # Generate compound image
            angle_images_frame = []
            for angle in PLANE_WAVE_ANGLES:
                angle_img_frame = generate_plane_wave_image(
                    x_scatter, y_scatter, z_scatter, amplitudes,
                    element_centers, even_idx, angle, X, Z, fx, c,
                    sigma_x=0.8, sigma_z=0.8, sigma_y=sigma_y, p_comp=p_comp
                )
                angle_images_frame.append(angle_img_frame)

            composite_image_frame = np.mean(angle_images_frame, axis=0)
            moving_rf_data.append(composite_image_frame.copy())
            env_frame = np.abs(hilbert(composite_image_frame, axis=0))
            env_norm_frame = env_frame / np.max(env_frame)
            moving_envelopes.append(env_norm_frame)

            if (frame + 1) % 10 == 0:
                print(f'Frame {frame+1}/{num_frames}')

        moving_envelopes = np.array(moving_envelopes)
        moving_rf_data = np.array(moving_rf_data)
        print('Done')

        # Convert to dB scale (range: -30 dB to 0 dB)
        ref_image_db = np.maximum(20*np.log10(env_norm_ref + 1e-10), -30)
        moving_images_db = np.maximum(20*np.log10(moving_envelopes + 1e-10), -30)

        # Accumulate for averaging
        if iteration == 0:
            # First iteration: initialize and save for GIF
            env_ref_sum = env_norm_ref.copy()
            moving_envelopes_sum = moving_envelopes.copy()
            rf_ref_sum = rf_data_ref.copy()
            moving_rf_sum = moving_rf_data.copy()
            first_iter_ref_db = ref_image_db.copy()
            first_iter_moving_db = moving_images_db.copy()
        else:
            # Subsequent iterations: accumulate
            env_ref_sum += env_norm_ref
            moving_envelopes_sum += moving_envelopes
            rf_ref_sum += rf_data_ref
            moving_rf_sum += moving_rf_data

    # Calculate averages across iterations
    env_norm_ref = env_ref_sum / num_iterations
    moving_envelopes = moving_envelopes_sum / num_iterations
    rf_data_ref = rf_ref_sum / num_iterations
    moving_rf_data = moving_rf_sum / num_iterations

    # Convert averaged data to dB scale for analysis (not for GIF)
    ref_image_db_avg = np.maximum(20*np.log10(env_norm_ref + 1e-10), -30)
    moving_images_db_avg = np.maximum(20*np.log10(moving_envelopes + 1e-10), -30)

    # Call save_images module for all outputs (NPZ, plots, videos)
    from save_images import save_all_outputs

    save_all_outputs(
        results_base=results_base,
        images_dir=images_dir,
        metadata_dir=metadata_dir,
        figures_dir=figures_dir,
        env_norm_ref=env_norm_ref,
        moving_envelopes=moving_envelopes,
        rf_data_ref=rf_data_ref,
        moving_rf_data=moving_rf_data,
        ref_image_db=first_iter_ref_db,
        moving_images_db=first_iter_moving_db,
        x_grid=x,
        z_grid=z,
        amplitudes=amplitudes,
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
        num_iterations=num_iterations
    )


if __name__ == '__main__':
    main()
