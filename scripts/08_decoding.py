import mne
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from tqdm import tqdm
import pickle as pkl


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

# importing from our local utils
import sys
sys.path.append("../scripts/")
from params import fnames, SUBJECT_TO, SRC_SPACING, VOL_SPACING, L_FREQ, H_FREQ, FILT_METHOD

from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.regress_out_contrast import RegressOutContrast, PrintShape

if __name__ == "__main__":
    parser = setup_argparser(description="Compute source time courses from epochs", subject=True)
    args = parser.parse_args()
    subject = args.subject


    src_path = fnames.src_combined(subject=subject, surf_spacing=SRC_SPACING, vol_spacing=VOL_SPACING)
    src_info = src_path.name.replace("-src.fif", "").replace(f"{subject}_", "")

    # loading pkl data
    fnames.stcs(subject=subject, src_info=src_info, subject_to=SUBJECT_TO)

    stcs_path = fnames.stcs(subject=subject, src_info=src_info, subject_to=SUBJECT_TO)
    with open(stcs_path, "rb") as f:
        stcs = pkl.load(f)


    # loading the corresponding epochs
    epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    epochs = mne.read_epochs(epochs_path, preload=False)

    # getting the target trials (stimulus 0/1)
    stim_epochs = epochs["stimulus"]
    metadata = stim_epochs.metadata

    # checking that the saved STCs correspond to stimulus trials and raising value error if not the case
    if len(stcs) != len(metadata):
        raise ValueError(
            "The number of STCs do not match the number of stimulis trials"
        )

    metadata["index"] = range(len(stim_epochs))

    # keep every trial with a valid PAS score
    metadata = metadata.loc[
        metadata["subjective_response"].isin([1, 2, 3, 4])
    ].copy()

    idx = metadata["index"]

    stcs = [stcs[i] for i in idx]

    # save to y
    y = metadata["subjective_response"]
   
    print(f"The number of chosen PAS responses for participant {subject} are: {metadata["subjective_response"].value_counts().sort_index()}")

    # getting contrast
    contrast = metadata["target_contrast"].to_numpy()
    print(f"THIS IS SHAPE OF CONTRAST: {contrast.ndim}")

    # setting up PAS comparisons

    # defining which trials belong to each comparison. The first is "No experience vs Weak glimpse" and so on.
    PAS_NE_WG = np.isin(y, [1, 2])
    PAS_WG_ACE = np.isin(y, [2, 3])
    PAS_ACE_CE = np.isin(y, [3, 4])

    # One target value per selected trial.
    y_NE_WG = y[PAS_NE_WG]
    y_WG_ACE = y[PAS_WG_ACE]
    y_ACE_CE = y[PAS_ACE_CE]

    print(f"The scores for PAS comparison NE VS WG for {subject} is: {y_NE_WG}")

    # Read labels from fsaverage
    labels = mne.read_labels_from_annot(
        "fsaverage",
        subjects_dir=fnames.subjects_dir,
    )

    def extract_label(label, stcs):
        label_stcs = []

        for stc in stcs:
            # We have to use MixedSourceEstimate because we have combined surface and volume source space (see 01_anatomy.py)
            if isinstance(stc, mne.MixedSourceEstimate):
                stc = stc.surface()
            label_stcs.append(stc.in_label(label))

        return label_stcs


    # Extract occipital and frontal sources?
    # Should we just use all sources on frontal and occipital?? I think Lau does it as shown below
    
    # Look up label names instead of using indexes.
    label_by_name = {label.name: label for label in labels}

    # Define which labels belong to each lobe (occipital and frontal) --> check https://surfer.nmr.mgh.harvard.edu/fswiki/CorticalParcellation
    labels_in_lobes = {
        "occipital": [
            "lateraloccipital",
            "lingual",
            "cuneus",
            "pericalcarine",
        ],
        "frontal": [
            "superiorfrontal",
            "rostralmiddlefrontal",
            "caudalmiddlefrontal",
            "parsopercularis",
            "parstriangularis",
            "parsorbitalis",
            "lateralorbitofrontal",
            "medialorbitofrontal",
            "precentral",
            "paracentral",
            "frontalpole",
        ],
    }

    # Combine the labels from both hemispheres into one label per lobe.
    rois = {} # corresponds to regions of interest (which for us is occipital and frontal)

    for roi_name, parcel_names in labels_in_lobes.items():
        selected_labels = [
            label_by_name[f"{parcel}-{hemi}"]
            for hemi in ("lh", "rh")
            for parcel in parcel_names
        ]

        combined_label = selected_labels[0]
        for label in selected_labels[1:]:
            combined_label = combined_label + label

        rois[roi_name] = combined_label

    # Extract sources using your updated function that handles mixed STCs.
    occipital_stcs = extract_label(rois["occipital"], stcs)
    frontal_stcs = extract_label(rois["frontal"], stcs)

    X_occipital = np.stack([stc.data for stc in occipital_stcs])
    X_frontal = np.stack([stc.data for stc in frontal_stcs])

    print(X_occipital.shape)  # trials × occipital sources × time samples
    print(X_frontal.shape)    # trials × frontal sources × time samples

    # Construct time-windows for VAN and P3a
    
    # 1. convert seconds to ms first
    times_ms = np.round(frontal_stcs[0].times * 1000)

    # 2. we use same timepoints as Lau does in his paper
    van_window = (times_ms >= 132) & (times_ms <= 320)
    p3a_window = (times_ms >= 324) & (times_ms <= 512)

    # 3. select all trials, all sources in the occipital and frontal lobes, and only the chosen times.
    # then we have the brain activity for this time window for every trial (for each lobe)
    # Lau also uses the same number of timepoints for both VAN and P3a, which is why we have 48 timepoints for both as shown below
    X_frontal_VAN    = X_frontal[:, :, van_window]
    X_frontal_P3a    = X_frontal[:, :, p3a_window]

    X_occipital_VAN  = X_occipital[:, :, van_window]
    X_occipital_P3a  = X_occipital[:, :, p3a_window]

    print(f"The shape of X (frontal) after applying VAN time-window is: {X_frontal_VAN.shape}")
    print(f"The shape of X (frontal) after applying P3a time-window is: {X_frontal_P3a.shape}")

    print(f"The shape of X (occipital) after applying VAN time-window is: {X_occipital_VAN.shape}")
    print(f"The shape of X (occipital) after applying P3a time-window is: {X_occipital_P3a.shape}")

    # Reshape data so we get: trials + sources x timepoints
    X_occipital_P3a = X_occipital_P3a.reshape(X_occipital_P3a.shape[0], -1)
    X_occipital_VAN = X_occipital_VAN.reshape(X_occipital_VAN.shape[0], -1)

    X_frontal_P3a = X_frontal_P3a.reshape(X_frontal_P3a.shape[0], -1)
    X_frontal_VAN = X_frontal_VAN.reshape(X_frontal_VAN.shape[0], -1)

    print(f"Reshaped data (without contrast) for X_frontal_VAN is: {X_frontal_VAN.shape}")
    print(f"Reshaped data (without contrast) for X_frontal_P3a is: {X_frontal_P3a.shape}")

    print(f"Reshaped data (without contrast) for X_occipital_VAN is: {X_occipital_VAN.shape}")
    print(f"Reshaped data (without contrast) for X_occipital_P3a is: {X_occipital_P3a.shape}")

    # Adding contrasts

    X_occipital_P3a = np.column_stack([
        X_occipital_P3a,
        contrast
    ])

    X_occipital_VAN = np.column_stack([
        X_occipital_VAN,
        contrast
    ])

    X_frontal_P3a = np.column_stack([
        X_frontal_P3a,
        contrast
    ])

    X_frontal_VAN = np.column_stack([
        X_frontal_VAN,
        contrast
    ])
    
    print(f"Reshaped data (with contrast) for X_frontal_VAN is: {X_frontal_VAN.shape}")
    print(f"Reshaped data (with contrast) for X_frontal_P3a is: {X_frontal_P3a.shape}")

    print(f"Reshaped data (with contrast) for X_occipital_VAN is: {X_occipital_VAN.shape}")
    print(f"Reshaped data (with contrast) for X_occipital_P3a is: {X_occipital_P3a.shape}")
    
    # # creating PAS comparisons for occipital/frontal sources at VAN/P3a

    # Occipital sources, VAN window
    X_occipital_VAN_NE_WG = X_occipital_VAN[PAS_NE_WG]
    X_occipital_VAN_WG_ACE = X_occipital_VAN[PAS_WG_ACE]
    X_occipital_VAN_ACE_CE = X_occipital_VAN[PAS_ACE_CE]

    # Occipital sources, P3a window
    X_occipital_P3a_NE_WG = X_occipital_P3a[PAS_NE_WG]
    X_occipital_P3a_WG_ACE = X_occipital_P3a[PAS_WG_ACE]
    X_occipital_P3a_ACE_CE = X_occipital_P3a[PAS_ACE_CE]

    # Frontal sources, VAN window
    X_frontal_VAN_NE_WG = X_frontal_VAN[PAS_NE_WG]
    X_frontal_VAN_WG_ACE = X_frontal_VAN[PAS_WG_ACE]
    X_frontal_VAN_ACE_CE = X_frontal_VAN[PAS_ACE_CE]

    # Frontal sources, P3a window
    X_frontal_P3a_NE_WG = X_frontal_P3a[PAS_NE_WG]
    X_frontal_P3a_WG_ACE = X_frontal_P3a[PAS_WG_ACE]
    X_frontal_P3a_ACE_CE = X_frontal_P3a[PAS_ACE_CE]

    # printing to see the shape and whether the PAS counts are correct in the shape
    print("Occipital VAN, NE–WG:", X_occipital_VAN_NE_WG.shape)
    print("Occipital VAN, WG–ACE:", X_occipital_VAN_WG_ACE.shape)
    print("Occipital VAN, ACE–CE:", X_occipital_VAN_ACE_CE.shape)

    print("Frontal VAN, NE–WG:", X_frontal_VAN_NE_WG.shape)
    print("Frontal VAN, WG–ACE:", X_frontal_VAN_WG_ACE.shape)
    print("Frontal VAN, ACE–CE:", X_frontal_VAN_ACE_CE.shape)

    print("Occipital P3a, NE–WG:", X_occipital_P3a_NE_WG.shape)
    print("Occipital P3a, WG–ACE:", X_occipital_P3a_WG_ACE.shape)
    print("Occipital P3a, ACE–CE:", X_occipital_P3a_ACE_CE.shape)

    print("Frontal P3a, NE–WG:", X_frontal_P3a_NE_WG.shape)
    print("Frontal P3a, WG–ACE:", X_frontal_P3a_WG_ACE.shape)
    print("Frontal P3a, ACE–CE:", X_frontal_P3a_ACE_CE.shape)

    # # Fitting classifiers now

    # Scaling and fitting logistic regression with class_weight = "balanced".
    # This is because we did not downsample PAS (we have unbalanced classes).
    # By using class_weight = "balanced", we penalize the model for being wrong on infrequent PAS scores compared to frequent one's.
    # We also regress out the contrast in a pipeline and use the remaining residuals as our MEG data to do the decoding analysis on. 

    pipeline = Pipeline([
        ("print_shape1", PrintShape(name="Before regression")),
        ("regress_out_contrast", RegressOutContrast()),
        ("print_shape2", PrintShape(name="After regression")),
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=5000)),
    ])

    ## define cv using stratified k-fold
    cross_val = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

    ## making pipeline using GridSearchCV to find the best hyperparamter (regularizing parameter)
    pipeline_tuned_for_GS = GridSearchCV(
        estimator = pipeline,
        param_grid={"lr__C": [0.0001, 0.001, 0.01, 0.1, 1]}, # defining a grid of different values for reg parameter (C)
        scoring = "balanced_accuracy", # We use balanced accuracy because we did not downsample PAS (we have unbalanced classes)
        cv = cross_val, # using the defined StratifiedKFold above
        refit = True,
        n_jobs = -1
    )

    # Defining our decoder to run the classifier
    def decode(X, y_pair):
        return cross_val_score(
            pipeline_tuned_for_GS,
            X,
            y_pair,
            cv=cross_val,
            scoring="balanced_accuracy",
        )

    # Occipital sources — VAN - for each PAS comparison
    scores_occipital_VAN_NE_WG = decode(X_occipital_VAN_NE_WG, y_NE_WG)
    scores_occipital_VAN_WG_ACE = decode(X_occipital_VAN_WG_ACE, y_WG_ACE)
    scores_occipital_VAN_ACE_CE = decode(X_occipital_VAN_ACE_CE, y_ACE_CE)

    print(f"Occipital VAN, NE–WG:  {scores_occipital_VAN_NE_WG.mean():.1%}")
    print(f"Occipital VAN, WG–ACE: {scores_occipital_VAN_WG_ACE.mean():.1%}")
    print(f"Occipital VAN, ACE–CE: {scores_occipital_VAN_ACE_CE.mean():.1%}")

    # Occipital sources — P3a - for each PAS comparison

    scores_occipital_P3a_NE_WG = decode(X_occipital_P3a_NE_WG, y_NE_WG)
    scores_occipital_P3a_WG_ACE = decode(X_occipital_P3a_WG_ACE, y_WG_ACE)
    scores_occipital_P3a_ACE_CE = decode(X_occipital_P3a_ACE_CE, y_ACE_CE)

    print(f"Occipital P3a, NE–WG:  {scores_occipital_P3a_NE_WG.mean():.1%}")
    print(f"Occipital P3a, WG–ACE: {scores_occipital_P3a_WG_ACE.mean():.1%}")
    print(f"Occipital P3a, ACE–CE: {scores_occipital_P3a_ACE_CE.mean():.1%}")

    # Frontal sources — VAN - fpr each PAS comparison

    scores_frontal_VAN_NE_WG = decode(X_frontal_VAN_NE_WG, y_NE_WG)
    scores_frontal_VAN_WG_ACE = decode(X_frontal_VAN_WG_ACE, y_WG_ACE)
    scores_frontal_VAN_ACE_CE = decode(X_frontal_VAN_ACE_CE, y_ACE_CE)

    print(f"Frontal VAN, NE–WG:  {scores_frontal_VAN_NE_WG.mean():.1%}")
    print(f"Frontal VAN, WG–ACE: {scores_frontal_VAN_WG_ACE.mean():.1%}")
    print(f"Frontal VAN, ACE–CE: {scores_frontal_VAN_ACE_CE.mean():.1%}")

    # Frontal sources — P3a - for each PAS comparison

    scores_frontal_P3a_NE_WG = decode(X_frontal_P3a_NE_WG, y_NE_WG)
    scores_frontal_P3a_WG_ACE = decode(X_frontal_P3a_WG_ACE, y_WG_ACE)
    scores_frontal_P3a_ACE_CE = decode(X_frontal_P3a_ACE_CE, y_ACE_CE)

    print(f"Frontal P3a, NE–WG:  {scores_frontal_P3a_NE_WG.mean():.1%}")
    print(f"Frontal P3a, WG–ACE: {scores_frontal_P3a_WG_ACE.mean():.1%}")
    print(f"Frontal P3a, ACE–CE: {scores_frontal_P3a_ACE_CE.mean():.1%}")

    # saving the results
    results_path = Path(fnames.decoding_results(subject=subject))
    results_path.parent.mkdir(parents=True, exist_ok=True)

    ## setting it up for each analyses 
    results = {
        ("occipital", "VAN", "NE–WG"): scores_occipital_VAN_NE_WG,
        ("occipital", "VAN", "WG–ACE"): scores_occipital_VAN_WG_ACE,
        ("occipital", "VAN", "ACE–CE"): scores_occipital_VAN_ACE_CE,

        ("occipital", "P3a", "NE–WG"): scores_occipital_P3a_NE_WG,
        ("occipital", "P3a", "WG–ACE"): scores_occipital_P3a_WG_ACE,
        ("occipital", "P3a", "ACE–CE"): scores_occipital_P3a_ACE_CE,

        ("frontal", "VAN", "NE–WG"): scores_frontal_VAN_NE_WG,
        ("frontal", "VAN", "WG–ACE"): scores_frontal_VAN_WG_ACE,
        ("frontal", "VAN", "ACE–CE"): scores_frontal_VAN_ACE_CE,

        ("frontal", "P3a", "NE–WG"): scores_frontal_P3a_NE_WG,
        ("frontal", "P3a", "WG–ACE"): scores_frontal_P3a_WG_ACE,
        ("frontal", "P3a", "ACE–CE"): scores_frontal_P3a_ACE_CE,
    }

    # we create one row per analysis, averaging across the outer CV folds.
    rows = []

    for (roi, window, comparison), scores in results.items():
        rows.append({
            "subject": str(subject),
            "ROI": roi,
            "window": window,
            "comparison": comparison,
            "balanced_accuracy": float(scores.mean()),
        })

    results_df = pd.DataFrame(rows)

    results_df.to_csv(results_path, index=False)

    print(results_df)
    print(f"Saved {len(results_df)} mean balanced accuracies to {results_path}")