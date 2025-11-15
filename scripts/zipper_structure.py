"""
Zipper Transducer Element Configuration Module

This module defines the 128x2-element zipper transducer configuration
for plane wave ultrasound imaging with speckle tracking.

Element Layout:
    Left side (y=-1.505mm):  128 elements (odd indices 0,2,4...254)
    Right side (y=+1.505mm): 128 elements (even indices 1,3,5...255)
    Element spacing: lambda/2 = 0.077 mm

Measurement Modes:
    - 'xz_velocity': Use left-side elements (odd) for ref, right-side (even) for moving
    - 'y_velocity':  Use left-right pair for y-direction velocity
"""

import numpy as np


def get_zipper_config(mode='xz_velocity', n_elements_per_side=128):
    """
    Get zipper transducer configuration for different measurement modes

    Parameters:
    -----------
    mode : str
        Measurement mode:
        - 'xz_velocity': Use left elements (ref) & right elements (moving)
        - 'y_velocity':  Use left-right pair for y-direction velocity
    n_elements_per_side : int
        Number of elements per side (default: 128)

    Returns:
    --------
    config : dict
        Dictionary containing:
        - 'N_elements': Total number of elements (256 for 128x2)
        - 'element_centers': Element center positions (N, 3) array
        - 'odd_idx': Reference frame element indices (left side)
        - 'even_idx': Moving frame element indices (right side)
        - 'mode': Current measurement mode
        - 'elem_width': Element width (m)
        - 'elem_height': Element height (m)
        - 'elem_pitch': Element pitch (m)
    """
    N_elements = n_elements_per_side * 2

    c = 1540
    fx = 10e6
    wavelength = c / fx
    elem_pitch = wavelength / 2
    elem_width = elem_pitch * 0.9
    elem_height = 6e-3

    y_left = -1.505e-3
    y_right = +1.505e-3

    aperture_size = (n_elements_per_side - 1) * elem_pitch
    x_start = -aperture_size / 2

    element_centers = np.zeros((N_elements, 3))

    for i in range(n_elements_per_side):
        x_pos = x_start + i * elem_pitch
        element_centers[i*2, :] = [x_pos, y_left, 0]
        element_centers[i*2 + 1, :] = [x_pos, y_right, 0]

    if mode == 'xz_velocity':
        odd_idx = np.arange(0, N_elements, 2)
        even_idx = np.arange(1, N_elements, 2)
    elif mode == 'y_velocity':
        odd_idx = np.arange(0, N_elements, 2)
        even_idx = np.arange(1, N_elements, 2)
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'xz_velocity' or 'y_velocity'")

    return {
        'N_elements': N_elements,
        'element_centers': element_centers,
        'odd_idx': odd_idx,
        'even_idx': even_idx,
        'mode': mode,
        'elem_width': elem_width,
        'elem_height': elem_height,
        'elem_pitch': elem_pitch,
        'n_elements_per_side': n_elements_per_side
    }


def print_element_info(config):
    """
    Print detailed element configuration information

    Parameters:
    -----------
    config : dict
        Configuration dictionary from get_zipper_config()
    """
    element_centers = config['element_centers']
    odd_idx = config['odd_idx']
    even_idx = config['even_idx']
    mode = config['mode']
    N_elements = config['N_elements']
    n_per_side = config['n_elements_per_side']
    elem_pitch = config['elem_pitch']

    print('\n==========================================================')
    print('Zipper Transducer Element Configuration')
    print('==========================================================')
    print(f'Total elements: {N_elements}')
    print(f'Elements per side: {n_per_side}')
    print(f'Element pitch: {elem_pitch*1e3:.4f} mm (lambda/2)')
    print(f'Measurement mode: {mode}')

    print(f'\nReference frame: {len(odd_idx)} elements (left side, indices 0,2,4...)')
    print(f'Moving frame: {len(even_idx)} elements (right side, indices 1,3,5...)')

    print(f'\nFirst 5 element positions (left side):')
    for i in range(min(5, len(odd_idx))):
        idx = odd_idx[i]
        print(f'  Element {idx}: x={element_centers[idx, 0]*1e3:.4f}mm, '
              f'y={element_centers[idx, 1]*1e3:.4f}mm, '
              f'z={element_centers[idx, 2]*1e3:.4f}mm')

    print(f'\nFirst 5 element positions (right side):')
    for i in range(min(5, len(even_idx))):
        idx = even_idx[i]
        print(f'  Element {idx}: x={element_centers[idx, 0]*1e3:.4f}mm, '
              f'y={element_centers[idx, 1]*1e3:.4f}mm, '
              f'z={element_centers[idx, 2]*1e3:.4f}mm')

    ref_pos = element_centers[odd_idx[0]]
    mov_pos = element_centers[even_idx[0]]
    dy = abs(ref_pos[1] - mov_pos[1]) * 1e3

    aperture_width = (n_per_side - 1) * elem_pitch * 1e3

    print(f'\nAperture parameters:')
    print(f'  Aperture width: {aperture_width:.3f} mm')
    print(f'  y-separation (left-right): {dy:.3f} mm')

    print('==========================================================')


def save_config_to_csv(config, filepath):
    """
    Save element configuration to CSV file

    Parameters:
    -----------
    config : dict
        Configuration dictionary from get_zipper_config()
    filepath : str
        Output CSV file path
    """
    import pandas as pd

    element_centers = config['element_centers']
    N_elements = config['N_elements']
    odd_idx = config['odd_idx']
    even_idx = config['even_idx']

    # Create role labels
    roles = [''] * N_elements
    for idx in odd_idx:
        roles[idx] = 'Reference'
    for idx in even_idx:
        roles[idx] = 'Moving'

    df = pd.DataFrame({
        'Element': range(N_elements),
        'x_mm': element_centers[:, 0] * 1e3,
        'y_mm': element_centers[:, 1] * 1e3,
        'z_mm': element_centers[:, 2] * 1e3,
        'Role': roles,
        'Mode': config['mode']
    })

    df.to_csv(filepath, index=False)
    print(f'Element configuration saved to: {filepath}')


if __name__ == '__main__':
    # Test the module
    print('\n' + '='*60)
    print('Testing zipper_structure.py')
    print('='*60)

    # Test xz velocity mode
    config_xz = get_zipper_config(mode='xz_velocity')
    print_element_info(config_xz)

    # Test y velocity mode
    config_y = get_zipper_config(mode='y_velocity')
    print_element_info(config_y)
