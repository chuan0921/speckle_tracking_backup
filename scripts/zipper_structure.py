"""
Zipper Transducer Element Configuration Module

This module defines the 4-element zipper transducer configuration
for plane wave ultrasound imaging with speckle tracking.

Element Layout:
    Left side (y=-1.505mm):  Element 0 & 1 (x-direction separated by 3mm)
    Right side (y=+1.505mm): Element 2 & 3 (x-direction separated by 3mm)

Measurement Modes:
    - 'xz_velocity': Use left-side elements (0 & 1) for xz plane velocity
    - 'y_velocity':  Use left-right pair (0 & 2) for y-direction velocity
"""

import numpy as np


def get_zipper_config(mode='xz_velocity'):
    """
    Get zipper transducer configuration for different measurement modes

    Parameters:
    -----------
    mode : str
        Measurement mode:
        - 'xz_velocity': Use Element 0 (ref) & Element 1 (moving) for xz velocity
        - 'y_velocity':  Use Element 0 (ref) & Element 2 (moving) for y velocity

    Returns:
    --------
    config : dict
        Dictionary containing:
        - 'N_elements': Number of elements (4)
        - 'data': Element geometry data array
        - 'element_centers': Element center positions (4, 3) array
        - 'odd_idx': Reference frame element indices
        - 'even_idx': Moving frame element indices
        - 'mode': Current measurement mode
        - 'elem_width': Element width (m)
        - 'elem_height': Element height (m)
    """
    N_elements = 4
    elem_width = 0.3e-3   # 300 μm
    elem_height = 6e-3    # 6 mm
    gap = 0.01e-3

    # 4-element configuration:
    # Element 0 (Left-1):  x=-0.155mm, y=-1.505mm - Reference frame
    # Element 1 (Left-2):  x=-3.155mm, y=-1.505mm - Moving frame (xz mode)
    # Element 2 (Right-1): x=-0.155mm, y=+1.505mm - Moving frame (y mode)
    # Element 3 (Right-2): x=-3.155mm, y=+1.505mm - For future use

    data = np.array([
        # Element 0 (Left-1): x=-0.155mm, y=-1.505mm - Reference frame
        [1, -0.155e-3-elem_width/2, -1.505e-3+elem_height/2, 0,
            -0.155e-3-elem_width/2, -1.505e-3-elem_height/2, 0,
            -0.155e-3+elem_width/2, -1.505e-3-elem_height/2, 0,
            -0.155e-3+elem_width/2, -1.505e-3+elem_height/2, 0,
            1, elem_width, elem_height, 0, 0, 0],

        # Element 1 (Left-2): x=-3.155mm, y=-1.505mm - Moving frame (xz)
        [2, -3.155e-3-elem_width/2, -1.505e-3+elem_height/2, 0,
            -3.155e-3-elem_width/2, -1.505e-3-elem_height/2, 0,
            -3.155e-3+elem_width/2, -1.505e-3-elem_height/2, 0,
            -3.155e-3+elem_width/2, -1.505e-3+elem_height/2, 0,
            1, elem_width, elem_height, 0, 0, 0],

        # Element 2 (Right-1): x=-0.155mm, y=+1.505mm - Moving frame (y)
        [3, -0.155e-3-elem_width/2, 1.505e-3+elem_height/2, 0,
            -0.155e-3-elem_width/2, 1.505e-3-elem_height/2, 0,
            -0.155e-3+elem_width/2, 1.505e-3-elem_height/2, 0,
            -0.155e-3+elem_width/2, 1.505e-3+elem_height/2, 0,
            1, elem_width, elem_height, 0, 0, 0],

        # Element 3 (Right-2): x=-3.155mm, y=+1.505mm - For future use
        [4, -3.155e-3-elem_width/2, 1.505e-3+elem_height/2, 0,
            -3.155e-3-elem_width/2, 1.505e-3-elem_height/2, 0,
            -3.155e-3+elem_width/2, 1.505e-3-elem_height/2, 0,
            -3.155e-3+elem_width/2, 1.505e-3+elem_height/2, 0,
            1, elem_width, elem_height, 0, 0, 0]
    ])

    # Calculate element centers (x, y, z) from four corners
    element_centers = np.zeros((N_elements, 3))
    for i in range(N_elements):
        x_coords = [data[i, 1], data[i, 4], data[i, 7], data[i, 10]]
        y_coords = [data[i, 2], data[i, 5], data[i, 8], data[i, 11]]
        z_coords = [data[i, 3], data[i, 6], data[i, 9], data[i, 12]]
        element_centers[i, :] = [np.mean(x_coords), np.mean(y_coords), np.mean(z_coords)]

    # Set element indices based on measurement mode
    if mode == 'xz_velocity':
        odd_idx = np.array([0])   # Element 0 (Left-1) for reference frame
        even_idx = np.array([1])  # Element 1 (Left-2) for moving frame
    elif mode == 'y_velocity':
        odd_idx = np.array([0])   # Element 0 (Left-1) for reference frame
        even_idx = np.array([2])  # Element 2 (Right-1) for moving frame
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'xz_velocity' or 'y_velocity'")

    return {
        'N_elements': N_elements,
        'data': data,
        'element_centers': element_centers,
        'odd_idx': odd_idx,
        'even_idx': even_idx,
        'mode': mode,
        'elem_width': elem_width,
        'elem_height': elem_height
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

    print('\n==========================================================')
    print('Zipper Transducer Element Configuration')
    print('==========================================================')
    print(f'Total elements: {N_elements}')
    print(f'Measurement mode: {mode}')
    print('\nAll element centers:')
    for i in range(N_elements):
        print(f'  Element {i}: x={element_centers[i, 0]*1e3:.4f}mm, '
              f'y={element_centers[i, 1]*1e3:.4f}mm, '
              f'z={element_centers[i, 2]*1e3:.4f}mm')

    print(f'\nReference frame element(s): {odd_idx}')
    print(f'Moving frame element(s): {even_idx}')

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

    if mode == 'xz_velocity':
        print(f'  Same y-plane: {dy < 0.001} (good for high NCC)')
        print(f'  x-separation: {dx:.2f}mm (suitable for xz velocity measurement)')
    elif mode == 'y_velocity':
        print(f'  Same x-position: {dx < 0.001}')
        print(f'  y-separation: {dy:.2f}mm (suitable for y velocity measurement)')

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
