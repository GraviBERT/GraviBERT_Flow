"""
Main script for generating ET gravitational wave datasets (v3).

Uses random sampling from astrophysically motivated priors instead of grid.
Supports SNR distribution, random inclination, sky location, and polarization.

Usage examples:
    # Default config (10k samples, SNR [5,35], power-law masses)
    python -m data_tools.generate_datasetv3

    # Custom config from file
    python -m data_tools.generate_datasetv3 --config my_config.json

    # Quick test run
    python -m data_tools.generate_datasetv3 --n-samples 100 --output test_run

    # Custom SNR range
    python -m data_tools.generate_datasetv3 --snr-min 8 --snr-max 50 --n-samples 50000
"""

import argparse
import os
from data_tools.noise_data_gen_v3 import ETSamplingConfig, generate_et_dataset_v3


def main():
    parser = argparse.ArgumentParser(
        description='Generate ET GW datasets v3 (random sampling, SNR distribution)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    # Default: 10k samples
  %(prog)s --config config.json               # From config file
  %(prog)s --n-samples 50000 --output big_run # 50k samples
  %(prog)s --snr-min 8 --snr-max 50           # Custom SNR range
        """
    )
    parser.add_argument('--config', type=str, help='Path to JSON configuration file')
    parser.add_argument('--n-samples', type=int, help='Number of samples to generate')
    parser.add_argument('--snr-min', type=float, help='Minimum target SNR')
    parser.add_argument('--snr-max', type=float, help='Maximum target SNR')
    parser.add_argument('--output', type=str, help='Output directory')
    parser.add_argument('--seed', type=int, help='Random seed for reproducibility')
    parser.add_argument('--sensitivity-file', type=str, help='Path to ET PSD/ASD file')
    parser.add_argument('--approximant', type=str, help='Waveform approximant (e.g. SEOBNRv4, IMRPhenomD)')
    parser.add_argument('--batch-size', type=int, help='Batch size for saving to disk')
    
    args = parser.parse_args()
    
    # Load or create configuration
    if args.config:
        if os.path.exists(args.config):
            print(f"Loading configuration from: {args.config}")
            config = ETSamplingConfig.load_json(args.config)
        else:
            print(f"Config file not found: {args.config}")
            return
    else:
        print("Using default ET configuration")
        config = ETSamplingConfig()
    
    # Apply command-line overrides
    if args.n_samples is not None:
        config.n_samples = args.n_samples
    if args.snr_min is not None:
        config.snr_min = args.snr_min
    if args.snr_max is not None:
        config.snr_max = args.snr_max
    if args.output is not None:
        config.output_dir = args.output
    if args.seed is not None:
        config.random_seed = args.seed
    if args.sensitivity_file is not None:
        config.sensitivity_file = args.sensitivity_file
    if args.approximant is not None:
        config.approximant = args.approximant
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    
    # Run generation
    results = generate_et_dataset_v3(config)
    
    print(f"\nDone! {results['total_saved']} waveforms saved to {config.output_dir}/")


if __name__ == "__main__":
    main()