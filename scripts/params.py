from pathlib import Path
from utils.fnames import FileNames


# ------------------------------------------------------------------
# PREPROCESSING PARAMETERS
# ------------------------------------------------------------------

## list of bad channels for each subject
BAD_CHANNELS = {
    "0190": ["MEG0922"],
    "0188": ["MEG0541", "MEG0922"],
    "0189": ["MEG2132", "MEG2142"],
    "0195": ["MEG0722"],
}

DATES = {
    "0190": "20260909_000000",
    "0188": "20260908_000000",
    "0189": "20260908_000000",
    "0191": "20260909_000000",
    "0192": "20260909_000000",
    "0193": "20260910_000000",
    "0194": "20260910_000000",
    "0195": "20260910_000000",
}


## Filtering
L_FREQ = 0.1
H_FREQ = 40
ICA_L_FREQ = 1
FILT_METHOD = "fir"

## Epoching
EPOCHS_TMIN = -0.2
EPOCHS_TMAX = 0.7
BASELINE = (None, 0) # from tmin to time of stimulation
DOWNSAMPLE_RATE = 250
EVENTS_MIN_DURATION = 0.002

EVENT_ID = {
    'stimulus/0': 1,
    'stimulus/1': 3,
    'mask':       4,
    'response_stimulus_0': 6,
    'response_stimulus_1': 8,
    'response_PAS_1': 10,
    'response_PAS_2': 12,
    'response_PAS_3': 14,
    'response_PAS_4': 16,
    'response_auto': 32,
    'response_PAS_auto':64
    }

# EVOKED
PAS_LABELS = {1: "NE", 2: "WG", 3: "ACE", 4: "CE"}
EVOKED_CONDS = list = ["stimulus/0", "stimulus/1"]
EVOKED_SENSORS = ['MEG2531', 'MEG2541', 'MEG2611','MEG2621']

# ICA
N_ICA_COMPONENTS = 0.99
ICA_METHOD = "fastica"
RANDOM_STATE = 42
ICA_DECIM = 10


# ------------------------------------------------------------------
# SOURCE MODELLING
# ------------------------------------------------------------------
SRC_SPACING = "oct6"
VOL_SPACING = 10
SUBJECT_TO = "fsaverage"

MINIMUM_NORM_METHOD = "MNE"

# ------------------------------------------------------------------
# EVOKED
# ------------------------------------------------------------------
EVOKED_CONDS = list = ["stimulus/0", "stimulus/1"]

# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------
# determining the user to find a nice place to save derivatives 
p = Path(__file__)

# uCloud_user = next(
#     part for part in p.parts
#     if "#" in part and part.split("#")[1].isdigit()
# )


fnames = FileNames()
fnames.add('root', '/work')
fnames.add('raw', '{root}/raw')


fnames.add('subjects_dir', '{root}/freesurfer')
#fnames.add('ucloud_memberfiles', '{root}'+f'/{uCloud_user}')
fnames.add('group3', '{root}/group3')
fnames.add('derivatives', '{group3}/derivatives')
fnames.add('meg_derivatives', '{derivatives}/MEG')


fnames.add('sub_meg_derivatives', '{meg_derivatives}/{subject}')
fnames.add('sub_raw', '{raw}/{subject}/{date}/workshop_2026_raw.fif')

# subject level derivatives
fnames.add('sub_filtered', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_meg.fif')
fnames.add('sub_filtered_ica', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA_meg.fif')
fnames.add('sub_ica', '{sub_meg_derivatives}/{subject}_ica.fif')
fnames.add('sub_filtered_ica_epochs', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA-epo.fif')
fnames.add('sub_filtered_ica_evoked', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA_{cond}-evoked.fif')
fnames.add('sub_behav', '{root}/behav/{subject}_experiment_data.csv')


# reports
fnames.add('reports', '{derivatives}/reports')
fnames.add('anatomy_report', '{reports}/{subject}/{subject}_anatomy_report.h5')
fnames.add('preproc_report', '{reports}/{subject}/{subject}_preproc_report.h5')


# SOURCE SPACE 
fnames.add('fwd', '{meg_derivatives}/fwd')
fnames.add('fwd_sub', '{fwd}/{subject}')

# trans
fnames.add('head_mri_t', '{subjects_dir}/trans/{subject}_head_mri-trans.fif')

# bem
fnames.add('bem_model', '{fwd_sub}/{subject}_bem.fif')
fnames.add('bem_sol', '{fwd_sub}/{subject}_bem_solution.fif')

# source spaces
fnames.add('src_surface', '{fwd_sub}/{subject}_surface-spacing-{surf_spacing}-src.fif')
fnames.add('src_volume', '{fwd_sub}/{subject}_volume-spacing-{vol_spacing}mm-src.fif')
fnames.add('src_combined', '{fwd_sub}/{subject}_combined-surface-spacing-{surf_spacing}-volume-spacing-{vol_spacing}mm-src.fif')


# forward model 
fnames.add('forward_model', '{fwd_sub}/{subject}_{src_info}-fwd.fif')

# morph
fnames.add('morph', '{fwd_sub}/{subject}_{src_info}_to_{subject_to}-morph.h5')
fnames.add('stcs', '{fwd_sub}/{subject}_{src_info}_to_{subject_to}-stcs.pkl')

# results
fnames.add('decoding_results', '{sub_meg_derivatives}/{subject}_decoding_results.csv')
fnames.add('figures', '{derivatives}/figures')
