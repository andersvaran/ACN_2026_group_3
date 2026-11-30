import mne
from pathlib import Path
import pickle

from params import SRC_SPACING, VOL_SPACING, L_FREQ, H_FREQ, FILT_METHOD, SUBJECT_TO, MINIMUM_NORM_METHOD, fnames
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report

from joblib import Parallel, delayed

if __name__ == "__main__":
    parser = setup_argparser(description="Compute source time courses from epochs", subject=True)
    args = parser.parse_args()
    subject = args.subject


    # ------------------------------------------------------------------
    # Prepare to load all the needed elements
    # ------------------------------------------------------------------

    src_path = fnames.src_combined(subject=subject, surf_spacing=SRC_SPACING, vol_spacing=VOL_SPACING)

    src_info = src_path.name.replace("-src.fif", "")
    src_info = src_info.replace(f"{subject}_", "")

    fwd_path = fnames.forward_model(subject=subject, src_info=src_info)

    morph_path = fnames.morph(subject=subject, src_info=src_info, subject_to=SUBJECT_TO)

    epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    
    # ------------------------------------------------------------------
    # Load epochs, and choose a subset of them (all targets for example as you may run into memory problems otherwise)
    # ------------------------------------------------------------------
    epochs = mne.read_epochs(epochs_path)
    epochs = epochs.drop_channels(epochs.info["bads"])
    epochs.pick("meg")

    epochs = epochs["stimulus"]
    # ------------------------------------------------------------------
    # Open a report
    # ------------------------------------------------------------------
    # TODO: path

    report_path = fnames.preproc_report(subject=subject)

    # TODO: 

    report = mne.open_report(report_path)

    # ------------------------------------------------------------------
    # Compute covariance between sensors for whitening and add to report
    # ------------------------------------------------------------------    
    # TODO: Compute noise covariance

    cond = ["stimulus/0", "stimulus/1"] # check what you called it in your own event id
    stim_epochs = epochs[cond]
    evoked = stim_epochs.average()

    noise_cov = mne.compute_covariance(inst=stim_epochs, tmin=None, tmax=0, n_jobs = -1)
    noise_cov.plot(epochs.info)

    # TODO: add covariance to report

    report.add_covariance(
        cov = noise_cov,
        info = epochs.info,
        title = f"Noise covariance for {subject}",
        replace = True
    )
    # ------------------------------------------------------------------
    # Inverse
    # ------------------------------------------------------------------    
    fwd = mne.read_forward_solution(fwd_path)
    # TODO: make inverse operator

    inverse_operator = mne.minimum_norm.make_inverse_operator(
    epochs.info, 
    fwd,
    noise_cov
    )

    # ------------------------------------------------------------------
    # Get source time courses
    # ------------------------------------------------------------------ 
    
    stcs = mne.minimum_norm.apply_inverse_epochs(
        epochs, inverse_operator,
        method=MINIMUM_NORM_METHOD,
        lambda2=1.0 / 9.0,
        return_generator=True
    )

    # ------------------------------------------------------------------
    # Morph to fsaverage to we can analyse at group level
    # ------------------------------------------------------------------ 
    morph = mne.read_source_morph(morph_path)
    #stcs_morphed = [morph.apply(stc) for stc in stcs]

    stcs_morphed = Parallel(n_jobs=-1)(
        delayed(morph.apply)(stc) for stc in stcs
    )

    # ------------------------------------------------------------------
    # Save morphed source time courses
    # ------------------------------------------------------------------ 
    # TODO: DEFINE WHERE YOU WANT TO SAVE THE STCS. We'll save them using pickle, so use .pkl as file ending
    stcs_path = fnames.stcs(subject=subject, src_info=src_info, subject_to=SUBJECT_TO)

    with open(stcs_path, "wb") as f:
        pickle.dump(stcs_morphed, f)


    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------ 
    save_report(report, report_path)