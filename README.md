# Hear It or See It: When Should a Piano Transcriber Trust Its Ears or Its Eyes?

CS5787 Deep Learning (Cornell Tech, Fall 2026), final project. Omar Shair (os256) and Guillermo Basterra (gb569).

Automatic piano transcription (which key was pressed, and when) is near-perfect on clean audio but breaks down in noisy rooms. A top-view camera is immune to acoustic noise, but frames get lost and hands or heads hide the keys. We study **audio-visual transcription that has to stay accurate when either sense is degraded**, on the [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) dataset:

1. **Audio expert:** we fine-tune Kong et al.'s piano transcription model with noise augmentation (onset F1 at 0 dB white noise: 44.5 → 91.4).
2. **Video experts:** a weak one we built (a temporal CNN on MediaPipe hand landmarks, onset F1 49.8) and a strong one (the released **V2N** model, which reads the keyboard pixels, onset F1 95.4).
3. **Gated fusion:** a small CNN (77k parameters), shared across the 88 keys, that re-weights the audio model's onset evidence with the video expert's, per key and per 10 ms frame. It is trained with **modality dropout** and simulated video damage.
4. **Two-sided stress test:** white, babble (6 talkers) and band-limited (1–8 kHz) noise at 20…−5 dB, × clean / 30% frames lost / half the keyboard hidden / no video.

## Main results

Note-onset F1 (%, 50 ms tolerance, micro-averaged over the 42,241 notes of the 9 PianoVAM test recordings), clean video:

| Audio condition | clean | white −5 dB | babble −5 dB | band −5 dB |
|---|---|---|---|---|
| Audio only (fine-tuned) | 97.8 | 83.6 | 27.1 | 94.8 |
| Video only (V2N) | 95.4 | 95.4 | 95.4 | 95.4 |
| Audio + PianoVAM rule filter | 97.6 | 84.7 | 37.2 | 94.8 |
| Fusion, trained on white noise | 98.6 | 97.4 | 62.2 | 98.2 |
| **Fusion, trained on white + babble** | **98.6** | **97.8** | **97.4** | **98.3** |

- **Fusion beats the best single sense in every condition that has video,** by up to +13.4 F1 (half the keyboard hidden + babble). With no video, it stays within 0–3 F1 of audio alone under white and band noise, and is far above it under babble.
- **White noise makes the audio model miss notes; speech babble makes it invent them** (precision 17% at −5 dB). A fusion model trained only on white noise follows those confident false alarms. Adding babble from *other* speakers to training fixes this, and the learned gate then moves trust from ears to eyes as the babble gets louder (mean gate 0.50 → 0.08).
- **Ablations:** the strength of the video expert matters most (the hand-landmark expert adds only 0.1–1.3 F1 under white noise). Modality dropout is essential when the video is damaged. The gate itself adds little except under babble.

Full tables: `results/fusion/` (fusion trained on white noise) and `results/fusion_mixed/` (trained on white + babble). The report is in the shared Drive folder.

## Run order

Every notebook runs in Google Colab and reads and writes the Drive folder `MyDrive/DL-FinalProject/` (layout below). Each notebook is self-contained: it defines all the code it needs. Times are approximate, on a Colab T4/L4.

| # | Notebook | What it does | GPU time |
|---|---|---|---|
| 01 | `01_preprocess_pianovam.ipynb` | Downloads PianoVAM (audio, hand skeletons, MIDI, labels, metadata), converts audio to 16 kHz and landmarks to arrays, saves to `data/PianoVAM/`. | CPU, once |
| 02 | `02_milestone_noise_sweep_and_rule_filter.ipynb` | Milestone: pretrained audio model under white noise; re-implementation of PianoVAM's fingertip rule filter; how well landmarks localize the played key. | ~30–60 min |
| 03 | `03_audio_model_noise_finetuning.ipynb` | Fine-tunes the audio model (Kong et al.) on train + ext-train with noise augmentation (80% of segments at SNR ~ U[−5, 25] dB). Saves `checkpoints/audio_finetune/best.pt`, then tests at 6 noise levels. | ≤ 2.5 h |
| 04 | `04_hand_landmark_model_and_ceiling.ipynb` | Trains the hand-landmark video model (key-centric temporal CNN). Computes the ceiling: which notes audio, hands, or either one find. | ≤ 2.5 h |
| 05 | `05_export_audio_probs_white_noise.ipynb` | Saves the audio model's per-key probability curves (validation + test, 6 white-noise levels) as fusion inputs. | ~30 min |
| 05b | `05b_real_noise_test_babble_band.ipynb` | Babble (LibriSpeech test-clean) and band noise on the test recordings. Audio-only results, listening samples, spectrograms. | ~30 min |
| 05c | `05c_babble_noise_for_fusion_training.ipynb` | Babble for the validation recordings (fusion training), from LibriSpeech dev-clean speakers, disjoint from the test babble. | ~20 min |
| 06 | `06_v2n_video_expert_export.ipynb` | Runs the authors' released V2N model on the validation + test videos and saves its probabilities. Checks the result reproduces their published predictions (95.4 / 94.7). | ~1 h |
| 07 | `07_gated_fusion_train_and_evaluate.ipynb` | Trains the fusion models and ablations, and scores every method × noise × video condition: tables, heatmaps, gate analysis. Set `TRAIN_NOISE = 'white'` (results in `results/fusion/`) or `'white+babble'` (results in `results/fusion_mixed/`). Saved models are reused when re-run. | 0.5–1.5 h |
| 08 | `08_figures_demo_and_pixel_check.ipynb` | Report figures (video damage, V2N evidence, piano roll) and the 20 s demo video. Optional: pixel-level check of the video-damage simulation (implemented, not run). | ~10 min (+1 h optional) |

To reproduce everything: 01 → 03 → 04 → 05 → 05b → 05c → 06 → 07 (`white`) → 07 (`white+babble`) → 08. Notebook 02 is the milestone and is independent of the rest.

## Repository layout

```
01_…08_*.ipynb            notebooks, in run order (above)
requirements.txt
results/
  milestone_full_test/    notebook 02 (milestone)
  audio_finetune/         notebook 03 (frozen vs fine-tuned, validation history) + real_noise_summary.csv (05b)
  hand_model/             notebook 04 (hand model test results, ceiling check)
  v2n/                    V2N's released test predictions scored with our metric + ceiling with V2N
  fusion/                 notebook 07, fusion trained on white noise: per-noise tables, heatmaps, gate, per-recording wins
  fusion_mixed/           notebook 07, fusion trained on white + babble
  fusion_mixed_vs_white.csv
  figures/                notebook 08: video damage examples, V2N evidence, piano-roll example
  samples/                listening clips (clean / white / babble / band at 0 and −5 dB), spectrograms, demo video
```

Cached predictions (`results/**/preds*/`), the dataset (`data/`) and model checkpoints are **not** in the repository. They live in the Drive folder.

## Google Drive layout (used by the notebooks)

```
MyDrive/DL-FinalProject/
  README.md                      this file
  code/                          notebooks 01–08 (with outputs), requirements.txt
  report/                        final report (PDF) and slides
  data/PianoVAM/                 Audio16k/, Landmarks/, TSV/, MIDI/, metadata.json            (01)
  checkpoints/audio_finetune/    best.pt (fine-tuned audio model, fp16), last.pt              (03)
  checkpoints/hand_model/        best.pt, decode.json                                         (04)
  checkpoints/v2n/               v2n_pianovam.safetensors (authors' release)                  (06)
  checkpoints/fusion/            fusion models trained on white noise + thresholds.json       (07)
  checkpoints/fusion_mixed/      fusion models trained on white + babble                      (07)
  results/audio_finetune/preds_* audio model notes per recording × noise condition            (03, 05b)
  results/audio_probs/           audio model probability curves (fusion inputs)                (05, 05b, 05c)
  results/v2n_probs/             V2N probability curves                                        (06)
  results/…                      same result folders as in this repository
```

Do not rename these folders: the notebooks use these paths. In the shared Drive folder, the notebooks and
`requirements.txt` are in `code/`, and the final report and slides are in `report/`.

## Models at a glance

| Model | Parameters | Input → output |
|---|---|---|
| Audio expert (Kong et al. note branch, fine-tuned) | 24.7 M | 16 kHz audio → per-key onset/offset/frame/velocity, 100 fps |
| Hand-landmark expert (ours) | 0.61 M | 3 nearest fingertips per key (60 fps) → onset / key-down |
| V2N video expert (released) | 28.2 M | 800×144 grayscale keyboard crop, 25 fps → onset / offset / key-down / velocity |
| Gated fusion (ours) | 77.5 k | 6 per-key curves (3 audio, 2 video, visibility) → fused onset curve, ±210 ms context |

## Data, models and licenses

- **PianoVAM v1.1** (Kim et al., ISMIR 2025), CC BY-NC-SA 4.0. Not redistributed here; notebook 01 downloads it.
- **V2N** (Kim et al., ISMIR 2026): code MIT; released weights CC BY-NC 4.0. Downloaded from the authors' GitHub release.
- **Kong et al.** pretrained transcription model, via the `piano_transcription_inference` package.
- **LibriSpeech** (Panayotov et al., 2015), CC BY 4.0: test-clean for test babble, dev-clean for training babble.

## Contributions

Guillermo Basterra built the data preprocessing (notebook 01) and led the presentation. Omar Shair designed the architecture and built and tested the models and experiments (notebooks 02–08). Both wrote the proposal and the report.

## Use of generative AI

Claude (Anthropic) assisted with writing code, this README and the report drafts. All experiments were run by us, and all numbers come from our runs.

## References

- Y. Kim et al. *PianoVAM: A Multimodal Piano Performance Dataset.* ISMIR 2025. arXiv:2509.08800
- Y. Kim, H. Sohn, J. Nam, A. Lerch. *Multi-Task Multi-Frame Visual Piano Transcription (V2N).* ISMIR 2026. arXiv:2608.03419
- Q. Kong et al. *High-resolution Piano Transcription with Pedals by Regressing Onset and Offset Times.* arXiv:2010.01815
- B. Shi et al. *AV-HuBERT.* ICLR 2022, arXiv:2201.02184; *Robust Self-Supervised Audio-Visual Speech Recognition.* Interspeech 2022, arXiv:2201.01763
- Y. Li et al. *A Two-Stage Audio-Visual Fusion Piano Transcription Model Based on the Attention Mechanism.* IEEE/ACM TASLP 2024
- V. Panayotov et al. *LibriSpeech.* ICASSP 2015
- C. Raffel et al. *mir_eval.* ISMIR 2014
