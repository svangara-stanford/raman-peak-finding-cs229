#!/usr/bin/env python3
"""
Demo script for Bayesian peak detection.

This script demonstrates the Bayesian peak detection system on real data.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.peak_detection_bayes import detect_peaks
from src.preprocessing import load_spectrum, subtract_baseline, denoise


def demo_single_spectrum():
    """Demo peak detection on a single spectrum."""
    print("Loading data...")
    
    # Load data
    wavenumbers = np.loadtxt("data/x-scale.txt")
    data = load_spectrum("data/0.txt")
    
    # Use first spectrum
    spectrum = data[0]
    
    # Apply preprocessing
    print("Applying preprocessing...")
    y = subtract_baseline(wavenumbers, spectrum)
    y = denoise(y)
    
    # Run Bayesian peak detection
    print("Running Bayesian peak detection...")
    peaks = detect_peaks(wavenumbers, y, n_iter=1000, burn_in=500, thin=5)
    
    # Display results
    print("\nPeak Detection Results:")
    print("=" * 50)
    
    for i, peak in enumerate(peaks):
        print(f"\nPeak {i+1}: {peak.meta['name']}")
        print(f"  Center: {peak.center:.2f} cm⁻¹")
        print(f"  Height: {peak.height:.4f}")
        print(f"  Width (FWHM): {peak.width:.2f} cm⁻¹")
        print(f"  Confidence: {peak.confidence:.3f}")
        
        if peak.meta['mu_CI95'][0] is not None:
            print(f"  95% CI Center: [{peak.meta['mu_CI95'][0]:.2f}, {peak.meta['mu_CI95'][1]:.2f}]")
            print(f"  95% CI Width: [{peak.meta['fwhm_CI95'][0]:.2f}, {peak.meta['fwhm_CI95'][1]:.2f}]")
            print(f"  95% CI Height: [{peak.meta['A_CI95'][0]:.4f}, {peak.meta['A_CI95'][1]:.4f}]")
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Plot spectrum
    plt.subplot(2, 1, 1)
    plt.plot(wavenumbers, y, 'b-', linewidth=1, label='Preprocessed Spectrum')
    
    # Plot detected peaks
    colors = ['red', 'green', 'orange']
    for i, peak in enumerate(peaks):
        if peak.confidence > 0.1:  # Only show peaks with reasonable confidence
            # Create Lorentzian peak
            gamma = peak.width / 2
            peak_curve = peak.height * (gamma**2) / ((wavenumbers - peak.center)**2 + gamma**2)
            plt.plot(wavenumbers, peak_curve, color=colors[i], linewidth=2, 
                    label=f'{peak.meta["name"]} (conf: {peak.confidence:.2f})')
    
    plt.xlabel('Wavenumber (cm⁻¹)')
    plt.ylabel('Intensity')
    plt.title('Bayesian Peak Detection Results')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot confidence bars
    plt.subplot(2, 1, 2)
    names = [peak.meta['name'] for peak in peaks]
    confidences = [peak.confidence for peak in peaks]
    
    bars = plt.bar(names, confidences, color=['red', 'green', 'orange'], alpha=0.7)
    plt.ylabel('Confidence (P(exists))')
    plt.title('Peak Existence Probabilities')
    plt.ylim(0, 1)
    
    # Add confidence values on bars
    for bar, conf in zip(bars, confidences):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{conf:.3f}', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    output_path = Path("output/bayesian_peak_detection_demo.png")
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
    
    plt.show()


def demo_synthetic_data():
    """Demo with synthetic data containing known peaks."""
    print("\n" + "="*60)
    print("Synthetic Data Demo")
    print("="*60)
    
    # Create synthetic wavenumber axis
    wavenumbers = np.linspace(400, 700, 1024)
    
    # Create synthetic spectrum with two peaks
    spectrum = np.zeros_like(wavenumbers)
    
    # Add A1g (charged) peak
    center1, width1, height1 = 595, 50, 15
    gamma1 = width1 / 2
    spectrum += height1 * (gamma1**2) / ((wavenumbers - center1)**2 + gamma1**2)
    
    # Add A1g (discharged) peak (smaller)
    center2, width2, height2 = 535, 40, 8
    gamma2 = width2 / 2
    spectrum += height2 * (gamma2**2) / ((wavenumbers - center2)**2 + gamma2**2)
    
    # Add noise
    spectrum += np.random.normal(0, 0.5, len(wavenumbers))
    
    # Run peak detection
    print("Running Bayesian peak detection on synthetic data...")
    peaks = detect_peaks(wavenumbers, spectrum, n_iter=1000, burn_in=500, thin=5)
    
    # Display results
    print("\nSynthetic Data Results:")
    print("-" * 30)
    
    for peak in peaks:
        print(f"{peak.meta['name']}: conf={peak.confidence:.3f}, "
              f"center={peak.center:.1f} cm⁻¹, height={peak.height:.2f}")
    
    # Expected: A1g (charged) and A1g (discharged) should have high confidence,
    # Eg should have low confidence


if __name__ == "__main__":
    print("Bayesian Peak Detection Demo")
    print("=" * 40)
    
    # Run demos
    demo_single_spectrum()
    demo_synthetic_data()
    
    print("\nDemo completed!")
