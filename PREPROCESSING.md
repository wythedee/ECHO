# Preparing EEG for ECHO

The 26 converters cover the 29 named recording configurations in [the encoder registry](FAST/dataset_metadata.py). `MI_Default` is a configuration template. Obtain each dataset separately from its provider and follow its access terms. The converters read local files. No EEG recordings, fitted parameters or answer sheets are distributed here.

## Quick start

Run from the repository root in a Python 3.12 environment. Preprocessing does not require a GPU or a model checkpoint.

```bash
python -m pip install -r requirements_preprocessing.txt
python FAST/preprocess.py --list
python FAST/test_preprocessing.py
python FAST/preprocess.py MI_04_BCI_IV_2a --raw-root ./raw --output-root ./prepared
```

For the last command, put A01 through A09 under `raw/MI/MI_BCI_IV_2a/`. Each subject needs both sessions, e.g. `A01T.gdf`, `A01E.gdf`, `true_labels/A01T.mat` and `true_labels/A01E.mat`. The converter epochs cue events, filters at 0.1–75 Hz, drops three EOG channels, resamples at 250 Hz and maps 22 channels to 75. It writes `prepared/MI/MI_04_BCI_IV_2a.h5`. Set the encoder and decoder dataset roots to the **prepared** directory.

**BCI IV 2a filtering caveat.** The archived implementation applies the 0.1 Hz high-pass after epoching. MNE can warn that its FIR filter is longer than the four-second epoch, with possible edge distortion. This order is retained for reproducibility. Filtering continuous recordings before epoching would change the result.

Use the CLI for each dataset. It runs the selected module in a subprocess, validates all staged files and refuses to replace existing outputs. Use a fresh output root for reruns. The default is one worker. Increase `--workers` only if RAM permits. Some converters retain all subjects in memory, and CHB-MIT and HeBin 2021 also use temporary disk space under the output root. Use a local filesystem with hard link support.

## Input layouts

Paths below are relative to `--raw-root`. Preserve the source filenames, channel order and label conventions used in the linked modules. Some datasets require previously exported trials. Only open trusted inputs, especially the DEAP and FACED pickle files. Keep local files, logs and resulting subject keys private.

| Dataset argument | Input directory and required files |
| --- | --- |
| [MI_01_KoreaU](FAST/EEG_Dataset/MI_01_SSVEP_KoreaU.py) | `MI/MI_KoreaU/BCI_dataset/DB_mat/session{1,2}/s*/EEG_MI.mat` |
| [MI_02_ShanghaiU](FAST/EEG_Dataset/MI_02_ShanghaiU.py) | `MI/MI_ShanghaiU/<subject>/d1.mat` through `d5.mat` |
| [MI_03_Shin2017A](FAST/EEG_Dataset/MI_03_Shin2017A.py) | `MI/MI_Shin2017A/subject <id>/with occular artifact/` with cnt.mat and mrk.mat |
| [MI_04_BCI_IV_2a](FAST/EEG_Dataset/MI_04_BCI_IV_2a.py) | `MI/MI_BCI_IV_2a/` as above |
| [MI_05_Weibo2014](FAST/EEG_Dataset/MI_05_Weibo2014.py) | `MI/MI_Weibo2014/s*.npz`, 60 channels, select labels 1 and 2 |
| [MI_06_Schirrmeister2017](FAST/EEG_Dataset/MI_06_Schirrmeister2017.py) | `MI/MI_Schirrmeister2017/s*.npz`, 128 channels, select labels 2 and 3 |
| [MI_07_Cho2017](FAST/EEG_Dataset/MI_07_Cho2017.py) | `MI/MI_Cho2017/s*.npz`, 64 channels, labels 0 and 1 |
| [MI_08_Track1_Few_shot](FAST/EEG_Dataset/MI_08_Track1_Few_shot.py) | `MI/MI_Track1_Few_shot/{Training set,Validation set}/Data_Sample*.mat` |
| [MI_09_Track4_Upper_limb](FAST/EEG_Dataset/MI_09_Track4_Upper_limb.py) | `MI/MI_Track4_Upper_limb/{Training set,Validation set}/sample*.mat` |
| [MI_10_HeBin2021_LR / MI_10_HeBin2021_UD](FAST/EEG_Dataset/MI_10_HeBin2021.py) | `MI/MI_HeBin2021/<subject>_Session_*.mat` |
| [MI_11_HeBin2024_LR / MI_11_HeBin2024_UD](FAST/EEG_Dataset/MI_11_HeBin2024.py) | `MI/MI_HeBin2024/<subject>/*.mat`, LR, UD and 2D session tags |
| [MI_12_PhysioNet](FAST/EEG_Dataset/MI_12_PhysioNet.py) | `MI/MI_PhysioNet/S*/S*R*.edf`, runs 03–14 |
| [MI_13_SHU](FAST/EEG_Dataset/MI_13_SHU.py) | `MI/MI_SHU/files/sub-*.mat` |
| [EMO_01_DEAP](FAST/EEG_Dataset/EMO_01_DEAP.py) | `EMO/EMO_01_DEAP/s*.dat`, Python preprocessed release, valence > 5 maps to 1 |
| [EMO_02_SEED_IV](FAST/EEG_Dataset/EMO_02_SEED_IV.py) | `EMO/EMO_02_SEED_IV/eeg_raw_data/{1,2,3}/*.mat` |
| [EMO_03_SEED_V](FAST/EEG_Dataset/EMO_03_SEED_V.py) | `EMO/EMO_03_SEED_V/EEG_raw/*.cnt` |
| [EMO_04_SEED](FAST/EEG_Dataset/EMO_04_SEED.py) | `EMO/EMO_04_SEED/SEED/Preprocessed_EEG/`, session MATs and label.mat |
| [EMO_05_THU-EP](FAST/EEG_Dataset/EMO_05_THU_EP.py) | `EMO/EMO_05_THU-EP/`, EEG_data/sub_*.mat and Ratings/ratings.mat |
| [EMO_06_FACED](FAST/EEG_Dataset/EMO_06_FACED.py) | `EMO/EMO_06_FACED/Processed_data/`, one pickled array per subject with 28 trials and 32 channels |
| [CS_04_BCIC_Track3](FAST/EEG_Dataset/CS_04_BCIC_Track3.py) | `CS/CS_04_BCIC_Track3/`, Training set, Validation set and Test set with Data_Sample*.mat. Supply test labels in the MATs or Test set/Track3_Answer Sheet_Test.xlsx |
| [EP_01_CHBMIT](FAST/EEG_Dataset/EP_01_CHBMIT.py) | `EP/EP_01_CHBMIT/chbXX/`, EDFs and chbXX-summary.txt |
| [MDD_01_Mumtaz](FAST/EEG_Dataset/MDD_01_Mumtaz.py) | `MDD/MDD_01_Mumtaz/`, resting H and MDD EDFs |
| [SLEEP_05_isruc_S1 / SLEEP_05_isruc_S3](FAST/EEG_Dataset/SLEEP_05_isruc.py) | `SLEEP/SLEEP_05_isruc/{S1,S3}_Data/`, mat/&lt;id&gt;.mat and &lt;id&gt;/&lt;id&gt;/&lt;id&gt;_1.txt |
| [STR_01_MentalArithmetic](FAST/EEG_Dataset/STR_01_MentalArithmetic.py) | `STR/STR_01_MentalArithmetic/eeg-during-mental-arithmetic-tasks-1.0.0/`, EDFs |
| [TUH_04_TUEV_Events](FAST/EEG_Dataset/TUH_04_TUEV_Events.py) | `TUH/TUH_04_TUEV_Events/edf/{train,eval}/<subject>/`, EDF and REC pairs |
| [ATTEN_01_GoNogo](FAST/EEG_Dataset/ATTEN_01_GoNogo.py) | `ATTEN/ATTEN_01_GoNogo/VP*/`, BrainVision headers, markers and signals. Set `ATTEN_ICA=0` to skip ICA |

For either HeBin year, request one direction to generate both LR and UD files. Request ISRUC groups separately. S3 is an encoder configuration. Its six MAT keys are F3_A2, C3_A2, O1_A2, F4_A1, C4_A1 and O2_A1, each shaped (epochs, samples). The converter accepts aligned annotations or 30 extra trailing labels.

MI_05–07 start at per-subject NPZ exports. These require numeric `x_data` (trials, channels, samples), `y_data` (trials,) and scalar `fs` in Hz. Use the module's `CH_NAMES` order and `SUBJECTS` filenames. The original raw-to-NPZ exporters are outside this release.

## What the converters preserve

Dataset-specific filtering, referencing, resampling and segmentation precede [the shared pipeline](FAST/EEG_Dataset/share.py). For each input block, clip at the 0.1 and 99.9 percentiles, subtract the global median and divide by the interquartile range. Zero or nonfinite IQR is an error. The [montage mapper](FAST/EEG_Montage/AdaptiveGrouping.py) matches names case-insensitively. Each target receives the sum of its contributors divided by their count **plus one**, preserving the original scaling. Missing targets stay zero. The 75 ordered keys of `ch75` define the electrode order behind CH001–CH075.

The CLI checks every written group for finite float32 EEG of shape (trials, 75, samples), nonempty trials and one in-range integer class ID per trial. FACED retains the original three 2,000-sample segments per trial. Verify subject coverage and split definitions before using the files. Some readers skip unavailable recordings, pool sessions or encode partitions as separate groups. Group counts need not equal participant counts. The synthetic tests check registry coverage, channel aliases, labels, DEAP segmentation, BCI IV 2a with a mocked GDF reader and NPZ/MAT conversion through HDF5. Real recording releases and checkpoint performance have not been independently validated here.
