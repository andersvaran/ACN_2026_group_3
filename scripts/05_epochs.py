
import mne
import numpy as np
import pandas as pd

from params import fnames, L_FREQ, H_FREQ, FILT_METHOD, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, EVENT_ID
from utils.argparser import setup_argparser
from utils.photodiode import (adjust_timing_of_events_photodiode)
from utils.logger import setup_report, save_report

import statistics


if __name__ == "__main__":
    parser = setup_argparser(description="Epoch the data", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Open preprocessing report
    # ------------------------------------------------------------------
    report_path = fnames.preproc_report(subject=subject)
    report = setup_report(report_path, title=f"Preprocessing Report | {subject} ")

    # ------------------------------------------------------------------
    # Load the ICA preprocessed data
    # ------------------------------------------------------------------
    # TODO: Use fnames to define the filepath

    preprocessed_ica_path = fnames.sub_filtered_ica(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)

    # TODO: Load the data

    preprocessed_ica = mne.io.read_raw_fif(preprocessed_ica_path, preload = True)

    # ------------------------------------------------------------------
    # Finding events
    # ------------------------------------------------------------------

    events = mne.find_events(preprocessed_ica, stim_channel="STI101", min_duration=0.002)
    
    event_id_dict = EVENT_ID

    # Creating a function for updating the events presented during an experiment (since different runs may contain different sets of events)

    def update_event_id(events, event_id): # ADD THIS TO UTILS DIRECTORY??
        
        unique_events = np.unique(events[:,2]) # Checking which events actually happened and assigning those to a list

        updated_events = {}

        for event in event_id:
            event_code = event_id[event]

            if event_code in np.unique(events[:,2]):
                updated_events[event] = event_code

        return updated_events
    
    actual_events_dict = update_event_id(events, event_id_dict)

    print(actual_events_dict)

    # ------------------------------------------------------------------
    # Plotting events
    # ------------------------------------------------------------------

    mne.viz.plot_events(events, event_id=actual_events_dict, first_samp=preprocessed_ica.first_samp);

    report.add_events(
        events,
        event_id = actual_events_dict, 
        title=f"Events for {subject}",
        sfreq = 1000,
        replace=True
    )

    # ------------------------------------------------------------------
    # Adjust for photodiode and trigger differences # UPDATE THIS TO INCORPORATE FALLING_EDGES()
    # ------------------------------------------------------------------
    
    if subject == "0188": # photodiode fell off
        adjusted_events = events.copy() # The code on the slide did not work because adjusted_events wasn't defined yet. My best solution is to just take a copy of events first and then add 36 (the mode). 
        adjusted_events[:, 0] + 36
    else:
        adjusted_events = adjust_timing_of_events_photodiode(
            preprocessed_ica, events, EVENT_ID,
            report = report, photodiode_ch_name="MISC002",
            stim_trigs=[1,3]
        )
    
    # ------------------------------------------------------------------
    # Creating the epochs
    # ------------------------------------------------------------------
    
    tmin, tmax = EPOCHS_TMIN, EPOCHS_TMAX

    epochs = mne.Epochs(
        preprocessed_ica, 
        events = adjusted_events, 
        event_id = actual_events_dict, 
        tmin = tmin, 
        tmax = tmax,  
        baseline = BASELINE, 
        reject = None,
        preload = True
    )

    epochs.resample(DOWNSAMPLE_RATE)

    # ------------------------------------------------------------------
    # Add metadata to epochs
    # ------------------------------------------------------------------
    
    # Load behavioural data
    behav_path = fnames.sub_behav(subject=subject)
    behav_data = pd.read_csv(behav_path)

    # Repeat each behavioral row 4 times
    behav_data_expanded = behav_data.loc[
        behav_data.index.repeat(4)
    ].reset_index(drop=True)

    # Add epoch type, repeating the sequence for every trial
    behav_data_expanded["epoch_type"] = [
        epoch_type
        for _ in range(len(behav_data))
        for epoch_type in ["target", "mask", "response", "PAS_rating"]
    ]

    # Check the result
    print(len(behav_data_expanded))
    
    epochs.metadata = behav_data_expanded

    # ------------------------------------------------------------------
    # Save epochs. Remember to include relevant parameters in file name
    # ------------------------------------------------------------------

    epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD) # Shouldn't l_freq = ICA_L_FREQ? 

    epochs.save(epochs_path, overwrite=True)

    # verifying that it went well with adding metadata after saving epochs!
    targets = epochs["trial_number"]
    targets.metadata["epoch_type"].unique()

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------

    report.add_epochs(
        epochs, 
        title=f"ICA epochs)", 
        psd=True, 
        replace=True
    )

    # TODO: save report
    save_report(report, report_path)