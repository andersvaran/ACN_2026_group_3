"""This script computed the evoked fields but also plots them to see if we see the VAN and P3a response across participants. This is done for all four PAS levels"""
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

from params import DATES, EVOKED_SENSORS, FILT_METHOD, H_FREQ, L_FREQ, fnames

pas_labels = {1: "NE", 2: "WG", 3: "ACE", 4: "CE"}
evokeds = {label: [] for label in pas_labels.values()}

# From 07: load epochs, reject bad trials, then average each condition.
for subject in DATES.keys():
    path = fnames.sub_filtered_ica_epochs(
        subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD
    )
    epochs = mne.read_epochs(path)
    epochs.drop_bad(
        reject={
            "grad": 4000e-13,
            "mag": 4e-12})

    # Group stimulus trials by the PAS rating in the trial metadata.
    stim_epochs = epochs["stimulus"]

    for score, label in pas_labels.items():
        epochs_cond = stim_epochs[(stim_epochs.metadata["subjective_response"] == score).to_numpy(dtype=bool)]
        evoked_cond = epochs_cond.average() # we average them to get our evoked
        evokeds[label].append(evoked_cond)

# now we can stack the participant averages, then average over participants and sensors and plot it
n_subjects = len(evokeds["NE"])

fig, ax = plt.subplots(figsize=(13, 5))

for label, cond_evokeds in evokeds.items():
    times = cond_evokeds[0].times
    data = np.stack([evoked.get_data(picks=EVOKED_SENSORS) for evoked in cond_evokeds])

    # Shape: participants x sensors x time
    grandaverage_evoked = data.mean(axis=(0, 1))
    ax.plot(times, grandaverage_evoked, label=label)

ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, zorder=1) # adding a dashed line at 0 jsut like in Lau's paper
ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.axvspan(0.132, 0.320, color="steelblue", alpha=0.12, label="VAN window")
ax.axvspan(0.324, 0.512, color="goldenrod", alpha=0.15, label="P3a window")
ax.set(xlabel="Time (s)", ylabel="Magnetic field (T)",
       title=f"Grand-average ERFs by PAS rating (n = {n_subjects})")
ax.legend()
fig.tight_layout()

# saving the figure as a png into its own folder
figure_dir = Path(fnames.figures)
figure_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(figure_dir / "grand_erfs_by_pas.png", dpi=300)
plt.show()
