import sys
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from methods.load.data_loader import Data

from methods.bias_correction.utils import export_posterior_samples_to_hdf5, load_posterior_samples_from_hdf5
from methods.bias_correction.utils import filter_biases
from methods.processing.transform import streamflow_to_nonexceedance, nonexceedance_to_streamflow
from methods.processing.add_subtract_upstream_flows import subtract_upstream_catchment_inflows
from methods.processing.hdf5 import get_hdf5_realization_numbers, extract_realization_from_hdf5, export_ensemble_to_hdf5
from methods.utils.directories import OUTPUT_DIR, PYWRDRB_DIR, DATA_DIR

from pywrdrb_node_data import obs_pub_site_matches

from config import FDC_QUANTILES

nxm = 'nhmv10'
dataset_name = f'obs_pub_{nxm}_BC_ObsScaled'


### Load bias estimate samples
output_fname = f'{OUTPUT_DIR}/{nxm}_pywrdrb_bias_posterior_samples.hdf5'
y_pred_raw = load_posterior_samples_from_hdf5(output_fname, return_type='dict')

filtered_fname = f'{OUTPUT_DIR}/{nxm}_pywrdrb_bias_posterior_samples_filtered.hdf5'
y_pred_filtered = load_posterior_samples_from_hdf5(filtered_fname, return_type='dict')
print(f'Loaded {len(y_pred_raw)} sites with raw bias samples and {len(y_pred_filtered)} sites with filtered bias samples.')

for site in y_pred_raw.keys():
    
    # Make a figure showing the 90% CI of biases for both the raw and filtered biases
    fig, ax = plt.subplots(figsize=(5, 5))
    
    ax.fill_between(FDC_QUANTILES[1:],
                    np.percentile(y_pred_raw[site], 1, axis=0)[1:],
                    np.percentile(y_pred_raw[site], 99, axis=0)[1:],
                    color='C0', alpha=0.5, label='Raw Biases 90% CI')
    ax.fill_between(FDC_QUANTILES[1:],
                    np.percentile(y_pred_filtered[site], 5, axis=0)[1:], 
                    np.percentile(y_pred_filtered[site], 95, axis=0)[1:],
                    color='C1', alpha=0.5, label='Filtered Biases 90% CI')
    ax.plot(FDC_QUANTILES[1:], np.median(y_pred_raw[site], axis=0)[1:], color='C0', label='Raw Biases Median')
    ax.plot(FDC_QUANTILES[1:], np.median(y_pred_filtered[site], axis=0)[1:], color='C1', label='Filtered Biases Median')
    # ax.set_yscale('symlog')
    ax.set_title(f'Site {site} Biases for FDC Correction')
    ax.legend()
    ax.set_xlabel('Non-exceedance Probability')
    ax.set_ylabel('Percentage Bias')
    plt.tight_layout()
    plt.savefig(f'figures/filtered_biases/{site}_bias_comparison.png')

