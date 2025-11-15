"""
L14-5w/60 Linear Array Transducer Implementation
Based on: He et al., IEEE TUFFC 2021
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Dict
import warnings

@dataclass
class TransducerSpecs:
    """Transducer specifications from paper"""
    model: str = "L14-5w/60"
    manufacturer: str = "Ultrasonix (BK Medical)"
    
    # Basic parameters
    num_elements: int = 128
    center_freq: float = 10e6  # Hz
    freq_range: Tuple[float, float] = (5e6, 14e6)  # Hz
    
    # Geometry
    aperture_width: float = 60e-3  # m
    element_pitch: float = None  # m, auto-calculated
    element_width: float = None  # m, auto-calculated
    kerf: float = 0.03e-3  # m
    
    # Imaging
    imaging_depth: float = 30e-3  # m
    imaging_width: float = 60e-3  # m
    
    # Acoustics
    sound_speed: float = 1540  # m/s
    wavelength: float = None  # m, auto-calculated
    
    # System
    sampling_freq: float = 40e6  # Hz
    gain: float = 0.60  # 60%
    dynamic_range: float = 70  # dB
    
    def __post_init__(self):
        if self.element_pitch is None:
            self.element_pitch = self.aperture_width / self.num_elements
        if self.element_width is None:
            self.element_width = self.element_pitch - self.kerf
        if self.wavelength is None:
            self.wavelength = self.sound_speed / self.center_freq


class L14_5w60_Transducer:
    """L14-5w/60 linear array transducer"""
    
    def __init__(self, verbose=True):
        self.specs = TransducerSpecs()
        self.verbose = verbose
        self._validate_specs()
        self._calculate_derived_params()
        
    def _validate_specs(self):
        """Validate parameters against paper specifications"""
        
        checks = [
            ("Elements", self.specs.num_elements, 128, 
             self.specs.num_elements == 128),
            ("Center freq (MHz)", self.specs.center_freq/1e6, 10.0,
             self.specs.center_freq == 10e6),
            ("Freq range (MHz)", f"{self.specs.freq_range[0]/1e6}-{self.specs.freq_range[1]/1e6}", 
             "5-14", self.specs.freq_range == (5e6, 14e6)),
            ("Aperture (mm)", self.specs.aperture_width*1e3, 60.0,
             abs(self.specs.aperture_width - 60e-3) < 1e-6),
            ("Depth (mm)", self.specs.imaging_depth*1e3, 30.0,
             abs(self.specs.imaging_depth - 30e-3) < 1e-6),
            ("Sound speed (m/s)", self.specs.sound_speed, 1540,
             self.specs.sound_speed == 1540),
            ("Sampling (MHz)", self.specs.sampling_freq/1e6, 40,
             self.specs.sampling_freq == 40e6),
            ("Gain (%)", self.specs.gain*100, 60,
             self.specs.gain == 0.60),
            ("Dynamic range (dB)", self.specs.dynamic_range, 70,
             self.specs.dynamic_range == 70),
        ]
        
        if self.verbose:
            print("\n" + "="*70)
            print("Transducer Parameter Validation")
            print("="*70)
            print(f"{'Parameter':<20} {'Current':<20} {'Paper':<20} {'Status'}")
            print("-"*70)
        
        all_passed = True
        for name, current, expected, passed in checks:
            if self.verbose:
                status = "PASS" if passed else "FAIL"
                print(f"{name:<20} {str(current):<20} {str(expected):<20} {status}")
            all_passed = all_passed and passed
        
        if self.verbose:
            print("-"*70)
            if all_passed:
                print("All parameters validated successfully")
            else:
                print("WARNING: Some parameters do not match paper specifications")
            print("="*70)
        
        if not all_passed:
            warnings.warn("Parameter mismatch detected")
        
        return all_passed
    
    def _calculate_derived_params(self):
        """Calculate derived parameters"""
        self.element_pitch = self.specs.element_pitch
        self.element_width = self.specs.element_width
        self.wavelength = self.specs.wavelength
        
        # Element positions centered at origin
        self.element_positions = np.arange(self.specs.num_elements) * self.element_pitch
        self.element_positions -= self.element_positions.mean()
        
        # F-number
        self.f_number = self.specs.imaging_depth / self.specs.aperture_width
        
        # Resolution estimates
        self.axial_resolution = self.wavelength / 2
        self.lateral_resolution = self.wavelength * self.f_number
        
    def get_summary(self) -> Dict:
        """Get transducer parameter summary"""
        return {
            "Basic": {
                "Model": self.specs.model,
                "Manufacturer": self.specs.manufacturer,
                "Elements": self.specs.num_elements,
            },
            "Frequency": {
                "Center (MHz)": self.specs.center_freq / 1e6,
                "Range (MHz)": f"{self.specs.freq_range[0]/1e6}-{self.specs.freq_range[1]/1e6}",
                "Wavelength (mm)": self.wavelength * 1e3,
            },
            "Geometry": {
                "Aperture (mm)": self.specs.aperture_width * 1e3,
                "Pitch (mm)": self.element_pitch * 1e3,
                "Width (mm)": self.element_width * 1e3,
                "Kerf (um)": self.specs.kerf * 1e6,
            },
            "Imaging": {
                "Depth (mm)": self.specs.imaging_depth * 1e3,
                "Width (mm)": self.specs.imaging_width * 1e3,
                "F-number": f"{self.f_number:.2f}",
            },
            "Resolution": {
                "Axial (mm)": f"{self.axial_resolution * 1e3:.3f}",
                "Lateral (mm)": f"{self.lateral_resolution * 1e3:.3f}",
            },
            "System": {
                "Sound speed (m/s)": self.specs.sound_speed,
                "Sampling (MHz)": self.specs.sampling_freq / 1e6,
                "Gain (%)": self.specs.gain * 100,
                "Dynamic range (dB)": self.specs.dynamic_range,
            }
        }
    
    def print_summary(self):
        """Print parameter summary"""
        summary = self.get_summary()
        
        print("\n" + "="*70)
        print(f"{'L14-5w/60 Transducer Summary':^70}")
        print("="*70)
        
        for category, params in summary.items():
            print(f"\n[{category}]")
            for key, value in params.items():
                print(f"  {key:<25} : {value}")
        
        print("="*70 + "\n")
    
    def visualize(self, save_fig=True):
        """Visualize transducer characteristics"""
        fig = plt.figure(figsize=(15, 10))
        
        # 1. Element array
        ax1 = plt.subplot(2, 3, 1)
        for i, pos in enumerate(self.element_positions):
            rect = plt.Rectangle((pos*1e3, 0), self.element_width*1e3, 5,
                                facecolor='steelblue', edgecolor='black', linewidth=0.5)
            ax1.add_patch(rect)
        ax1.set_xlim(-35, 35)
        ax1.set_ylim(-1, 6)
        ax1.set_xlabel('Lateral Position (mm)')
        ax1.set_ylabel('Height (mm)')
        ax1.set_title('Element Array (Center Region)')
        ax1.grid(True, alpha=0.3)
        ax1.axvline(x=0, color='r', linestyle='--', linewidth=1, alpha=0.5)
        
        # 2. Frequency response
        ax2 = plt.subplot(2, 3, 2)
        freqs = np.linspace(1e6, 20e6, 1000)
        response = np.exp(-((freqs - self.specs.center_freq)**2) / (2 * (3e6)**2))
        ax2.plot(freqs/1e6, response, 'b-', linewidth=2)
        ax2.axvline(x=self.specs.center_freq/1e6, color='r', 
                   linestyle='--', label=f'Center: {self.specs.center_freq/1e6:.0f} MHz')
        ax2.axvline(x=self.specs.freq_range[0]/1e6, color='g', 
                   linestyle='--', alpha=0.5, label='Range')
        ax2.axvline(x=self.specs.freq_range[1]/1e6, color='g', 
                   linestyle='--', alpha=0.5)
        ax2.set_xlabel('Frequency (MHz)')
        ax2.set_ylabel('Normalized Response')
        ax2.set_title('Frequency Response')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Imaging region
        ax3 = plt.subplot(2, 3, 3)
        for i, pos in enumerate(self.element_positions[::4]):
            rect = plt.Rectangle((pos*1e3, 0), self.element_width*1e3*4, 2,
                                facecolor='steelblue', edgecolor='black')
            ax3.add_patch(rect)
        imaging_rect = plt.Rectangle((-self.specs.imaging_width*1e3/2, 0),
                                     self.specs.imaging_width*1e3,
                                     self.specs.imaging_depth*1e3,
                                     facecolor='lightblue', alpha=0.3,
                                     edgecolor='blue', linewidth=2)
        ax3.add_patch(imaging_rect)
        ax3.set_xlim(-35, 35)
        ax3.set_ylim(-5, 35)
        ax3.set_xlabel('Lateral (mm)')
        ax3.set_ylabel('Depth (mm)')
        ax3.set_title('Imaging Region')
        ax3.grid(True, alpha=0.3)
        ax3.invert_yaxis()
        
        # 4. Element geometry
        ax4 = plt.subplot(2, 3, 4)
        pitch_data = [self.element_pitch*1e3, self.element_width*1e3, self.specs.kerf*1e6/1000]
        labels = ['Pitch', 'Width', 'Kerf']
        colors = ['steelblue', 'lightblue', 'gray']
        bars = ax4.bar(labels, pitch_data, color=colors, edgecolor='black')
        ax4.set_ylabel('Size (mm)')
        ax4.set_title('Element Geometry')
        ax4.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, pitch_data):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}', ha='center', va='bottom')
        
        # 5. Resolution
        ax5 = plt.subplot(2, 3, 5)
        resolution_data = [self.axial_resolution*1e3, self.lateral_resolution*1e3]
        labels = ['Axial', 'Lateral']
        colors = ['coral', 'lightcoral']
        bars = ax5.bar(labels, resolution_data, color=colors, edgecolor='black')
        ax5.set_ylabel('Resolution (mm)')
        ax5.set_title('Spatial Resolution')
        ax5.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, resolution_data):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}', ha='center', va='bottom')
        
        # 6. Parameter overview
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        
        info_text = f"""
        Model: {self.specs.model}
        
        [Array Configuration]
        Elements: {self.specs.num_elements}
        Aperture: {self.specs.aperture_width*1e3:.1f} mm
        Pitch: {self.element_pitch*1e3:.3f} mm
        
        [Frequency]
        Center: {self.specs.center_freq/1e6:.1f} MHz
        Range: {self.specs.freq_range[0]/1e6:.0f}-{self.specs.freq_range[1]/1e6:.0f} MHz
        Wavelength: {self.wavelength*1e3:.3f} mm
        
        [Imaging]
        Depth: {self.specs.imaging_depth*1e3:.1f} mm
        Width: {self.specs.imaging_width*1e3:.1f} mm
        F-number: {self.f_number:.2f}
        
        [Resolution]
        Axial: {self.axial_resolution*1e3:.3f} mm
        Lateral: {self.lateral_resolution*1e3:.3f} mm
        """
        
        ax6.text(0.1, 0.9, info_text, transform=ax6.transAxes,
                fontsize=10, verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_fig:
            filename = 'L14_5w60_transducer_analysis.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            if self.verbose:
                print(f"Figure saved: {filename}")
        
        plt.show()
    
    def print_verification(self):
        """Print additional verification calculations"""
        print("\n" + "="*70)
        print("Additional Verification")
        print("="*70)
        
        total_width = self.specs.num_elements * self.element_width * 1e3
        aperture = self.specs.aperture_width * 1e3
        wavelength_pitch_ratio = self.wavelength / self.element_pitch
        nyquist_freq = 2 * self.specs.freq_range[1] / 1e6
        actual_freq = self.specs.sampling_freq / 1e6
        oversampling = self.specs.sampling_freq / (2 * self.specs.freq_range[1])
        
        print(f"Total element width: {total_width:.2f} mm")
        print(f"Total aperture width: {aperture:.2f} mm")
        print(f"Wavelength/pitch ratio: {wavelength_pitch_ratio:.2f} (should be < 2)")
        print(f"Nyquist sampling rate: {nyquist_freq:.1f} MHz")
        print(f"Actual sampling rate: {actual_freq:.1f} MHz")
        print(f"Oversampling factor: {oversampling:.1f}x")
        print("="*70 + "\n")


def main():
    """Main test program"""
    print("\n" + "="*70)
    print("L14-5w/60 Linear Array Transducer Test")
    print("Reference: He et al., IEEE TUFFC 2021")
    print("="*70)
    
    # Create transducer instance
    transducer = L14_5w60_Transducer(verbose=True)
    
    # Print summary
    transducer.print_summary()
    
    # Additional verification
    transducer.print_verification()
    
    # Visualize
    print("Generating visualization...")
    transducer.visualize(save_fig=True)
    
    print("Test completed. Transducer ready for plane wave imaging.\n")


if __name__ == "__main__":
    main()
