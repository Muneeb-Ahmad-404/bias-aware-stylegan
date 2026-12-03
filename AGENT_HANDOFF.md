# AGENT HANDOFF — Bias-Aware Skin Disease Synthesis Pipeline (FYP)

**Last Updated:** 2026-12-03  
**Workspace:** `c:\Users\HP\bias-aware-stylegan`  
**GitHub Repo:** `https://github.com/Muneeb-Ahmad-404/bias-aware-stylegan.git`  
**Active Branch:** `experiment/m500-baseline` (HEAD: `7d8d755`)  
**Git Author Config:** `Zarminaa <zarrminaa@gmail.com>` (keep this author for commits unless user specifies otherwise)  
**DVC Remote:** `origin_processed` → `https://dagshub.com/muneeb-ahmad-404/processed-data.dvc` (auth via Colab Secrets `DAGSHUB_USERNAME=Zarminaa`, `DAGSHUB_TOKEN`)  

---

## 1. Project Context & Team
- **Title (from Mid-Report):** *Addressing Skin Tone Bias in Melanoma Detection Through Dual-Conditioned Synthetic Data Generation*
- **Team:** Muneeb Ahmad (`FA23-BSE-145`), Zarmina (`FA23-BSE-198`), and Moazzam (`Moazzamkhan19`, taking over / assisting midway)
- **Institution:** COMSATS University Islamabad, Lahore Campus — BSc Software Engineering FYP
- **Supervisor:** Dr. Jawad Shafee (Co-Supervisor: Dr. Shahid Bhatti)
- **Compute Constraint:** Free-tier **Google Colab T4 GPU (15 GB VRAM)** only. No local GPU.
- **User Constraint:** User has limited ML/GAN background — give explicit, step-by-step instructions and avoid circular debugging. Communicate concisely in English (user sometimes writes in Roman Urdu).

---

## 2. Source-of-Truth Mid-Report Requirements
Mid-report `.docx` was reviewed (`media_1795720071354_8e504593.docx`, dated `09-03-2026`).

### Functional Requirements (`FR1–FR12`)
- **FR1:** Load melanoma images and labels from ISIC 2020 (primary dermoscopic pipeline; Fitzpatrick17k/HAM10000/etc. as separate experiments).
- **FR2:** Remove exact duplicate images before training (SHA-256).
- **FR3:** Enforce `512 × 512` resolution.
- **FR4:** Assign ITA value per image using published **EfficientNet-B0 labeller** (Benčević et al., `arXiv:2602.10265`, public repo: `https://github.com/marinbenc/nn_colorimetry_dermatoscopy`).
- **FR5:** Fine-tune pretrained StyleGAN2-ADA conditioned on ITA (Section 4.4 specifies **ITA-bin class conditioning** via discrete bins).
- **FR6:** Generate melanoma images for a user-specified ITA range.
- **FR7:** Generate `≥ 5,000` synthetic images balanced across ITA ranges and report achieved distribution.
- **FR8:** Calculate **FID** and **diversity measure** of the generated set.
- **FR9:** Train downstream melanoma classifier on real-only vs real + synthetic data (EfficientNet-B0 or ResNet-50 from ImageNet weights).
- **FR10:** Report sensitivity and ROC-AUC by ITA group and lightest-to-darkest gap.
- **FR11:** Run ITA labeller on synthetic images with known target tone and return deviation (`ITA_predicted` vs `ITA_set`).
- **FR12:** Export blinded review set for clinical review.

### Non-Functional Requirements (`NFR1–NFR7`)
- **NFR1:** Public code, configs, seeds, and model weights.
- **NFR2:** Single GPU training/generation on Colab/Kaggle.
- **NFR3:** **FID < 50**.
- **NFR4:** **≥ 70%** realism rating by 3–4 blinded clinicians.
- **NFR5:** Public data only.
- **NFR6:** State explicitly that labeller was validated only against MSKCC labels (ITA treated as consistent, not clinically ground-truth accurate).
- **NFR7:** Record inputs, outputs, and parameters for every pipeline stage.
- **Final Report Appendices:** Turnitin Similarity Report (Appendix A) + Turnitin AI Report (Appendix B).

---

## 3. Repository Structure & Implemented Code

### `src/` Modules
- `src/evaluation/ita.py` — CIE L\*a\*b\* colorimetric ITA estimator with dermoscope vignette masking and `b* <= 0` cool/pink lighting fix. Defines `ITA_BINS`:
  - `0 = Very Light (I)` (`> 55°`)
  - `1 = Light (II)` (`41° to 55°`)
  - `2 = Intermediate (III)` (`28° to 41°`)
  - `3 = Tan (IV)` (`10° to 28°`)
  - `4 = Brown (V)` (`-30° to 10°`)
  - `5 = Dark (VI)` (`<= -30°`)
- `src/data/curate_dark_skin.py` — Filters dark-skin subsets, handles SHA-256 deduplication (`FR2`), resolves Fitzpatrick17k folder mismatches (`_build_raw_image_index()`, `_resolve_image_path()`), exports ITA-bin `dataset.json`, and supports separate clinical vs dermoscopic subset exports.
- `src/evaluation/fairness.py` — Computes per-ITA-bin sensitivity, specificity, ROC-AUC, and lightest-to-darkest gap (`FR10`). **Built, not yet run.**
- `src/evaluation/clinical_review.py` — Exports blinded `case_XXXX.png`, `review_sheet.csv`, `review_key.csv` (`FR12`, `NFR4`). **Built, not yet run.**
- `src/classifier/` — **Empty** (`__init__.py` only). Needs downstream classifier implementation for Notebook 07.
- `src/style2gan/` — **Empty** (`__init__.py` only).
- `src/data/ingest.py`, `src/data/integration.py`, `src/data/validate.py` — Earlier ingestion/integration/validation scripts.

### Data & Model State
- `models/pretrained/M500.pkl.dvc` — Pretrained StyleGAN2-ADA (`351 MB`, `512×512`, `z_dim=512`, `c_dim=0` unconditional, trained on **clinical** melanoma photos by Seung Seog Han / Figshare). Tracked in DVC.
- `data/integrated/metadata.csv` — `1,074` rows (`584` `ISIC_` dermoscopic + `490` Fitzpatrick17k clinical). Tracked in Git.
- **Actual dataset images are NOT in GitHub or DVC** (`data/raw/`, `data/processed/`, `data/cleaned/`, `data/splits/` are `.gitignore`d). Colab notebooks download images at runtime from Kaggle or ISIC Archive API.
- **Untracked local files (`git status`):** `notebooks/StyleGAN2_ADA_Combined_Dataset_Training.ipynb` and `reports/logs/progress_log_2026-11-26_27.pdf`.
- **Security issue (pending):** DagsHub token is hardcoded in `notebooks/01_m500_inference.ipynb` (lines 713–714) — needs rotation & scrubbing.

---

## 4. Notebooks Completed & Verified Results (`NB 01 → NB 06`)

1. **`notebooks/01_m500_inference.ipynb`** — Baseline `M500.pkl` inference verification on Colab.
2. **`notebooks/02_m500_baseline_bias_ita.ipynb`** — Audited `500` unconditional `M500.pkl` images.
   - **Result:** `62%` Very Light/Light (`37.4%` Very Light I, `24.6%` Light II, `15.0%` Intermediate III, `12.8%` Tan IV, `7.0%` Brown V, `3.2%` Dark VI); mean ITA `41.86°`.
3. **`notebooks/03_curate_dark_skin_dataset.ipynb`** — Curated **139** dark-skin ISIC 2020 dermoscopic melanoma images (`ITA ≤ 28°`).
4. **`notebooks/04_m500_finetune_darkskin.ipynb`** — Fine-tuned `M500.pkl` on the `139` dark-skin ISIC 2020 dermoscopic images (`--batch=4`, `--kimg=8`).
   - **Result:** Tan–Dark shifted **`23% → 92%`**, mean ITA **`41.86° → 10.30°`**.
   - **Drawback:** Some lesion-shape repetition (`N=139`, no `--freezed`) + dermoscopic-vs-clinical domain mismatch with `M500.pkl`.
5. **`notebooks/05_m500_finetune_fitzpatrick_clinical.ipynb`** — Fine-tuned `M500.pkl` on Fitzpatrick17k clinical dark-skin images (`--freezed=4`).
   - **Result:** Brown (V) rose to `~41%`, **but `~25–30%` of images had severe neon-magenta saturation artifacts** from default ADA color augmentations (`hue`, `lumaflip`, `saturation`) + noisy web borders. Documented as failed experiment.
6. **`notebooks/06_conditioned_balanced_generation.ipynb`** — **Ran on Colab (commits `b361c5c`, `97c565b`, `7d8d755`).**
   - **Dataset:** Downloaded **508** `clinical: close-up` melanoma images from public ISIC Archive API v2 (`450` MILK10k + `52` PAD-UFES-20 + `6` other ISIC), SHA-256 deduplicated, resized `512×512`, ITA-labeled into bins `0–5`. (Domain-aligned with clinical `M500.pkl`.)
   - **Conditioning Conversion:** Cell 6 converts `M500.pkl` (`c_dim=0`) → `M500_cond6_init.pkl` (`c_dim=6`), keeping `z`-path weights and zero-initializing `c`-path.
   - **Training:** `--cfg=stylegan2 --batch=4 --gamma=5 --cond=1 --mirror=1 --aug=ada --target=0.6 --freezed=4 --kimg=8` with `train.py` `AugmentPipe` color kwargs (`brightness`, `contrast`, `lumaflip`, `hue`, `saturation`) patched to `=0` (geometric-only).
   - **Generated Output:** **5,004 balanced synthetic clinical melanoma images** (`834` per bin `0–5`, `truncation_psi=0.85`). Saved checkpoint to Google Drive (`M500_cond_clinical_8kimg.pkl`).
   - **FID Score:** **`84.37`** (`clean-fid`, 5,004 generated vs 508 real). Does **not** meet `NFR3` (`FID < 50`) yet.
   - **Pending:** User has not yet pasted NB 06 Cell 4 bin counts, `baseline_vs_conditioned.png`, or `per_bin_samples.png` (waiting on Zarmina's review).

---

## 5. Critical Technical Fixes (Do Not Regress!)
When running `NVlabs/stylegan3` on Google Colab (PyTorch 2.x+, CUDA 13, Python 3.13, T4 15GB):
1. **`InfiniteSampler` crash:** Replace `super().__init__(dataset)` with `super().__init__()` in `/content/stylegan3/torch_utils/misc.py`.
2. **CUDA op compilation failure (`bias_act.py`, `upfirdn2d.py`) + retry spam:** Short-circuit `def _init():` to `return False # patched` so PyTorch `ref` impl runs cleanly without thousands of `"Failed!"` retries.
3. **VRAM limit:** Use `--batch=4` on T4 (`--batch=8` hits `14.26/15 GB` and thrashes).
4. **No `--augpipe` CLI flag in `NVlabs/stylegan3/train.py`:** `train.py` hardcodes `AugmentPipe` kwargs; patch `brightness=0, contrast=0, lumaflip=0, hue=0, saturation=0` directly in `train.py` for geometric-only augmentation.
5. **JSON serialization of `clean-fid` output:** Cast `float(fid_score)` and `bool(fid_score < 50)` before `json.dump()`.
6. **PowerShell on Windows:** `&&` is unsupported; use `;` with `if ($LASTEXITCODE -eq 0)`.

---

## 6. Open Gaps & Exact Next Steps for Next Agent

### Immediate Decisions / Actions
1. **Check NB 06 Visuals & Fix FID (`NFR3: FID < 50`):**
   - Ask user for NB 06 Cell 4 bin counts + Cell 8 `per_bin_samples.png` & `baseline_vs_conditioned.png`.
   - Quick 5-min test: re-generate & compute FID from saved `M500_cond_clinical_8kimg.pkl` at `truncation_psi=1.0` (standard for FID; `0.85` hurts FID).
   - If still `> 50`: resume training from `M500_cond_clinical_8kimg.pkl` for `+16 kimg` (total `24 kimg`) and also report **KID** (unbiased for `N=508` real images).
2. **Dermoscopic Primary Pipeline Alignment (User flagged this!):**
   - Mid-report (`FR1`, `FR4`, `FR5`) specifies **ISIC 2020 dermoscopic** + **Benčević et al. EfficientNet-B0 ITA labeller** (`https://github.com/marinbenc/nn_colorimetry_dermatoscopy`).
   - **Important:** User explicitly stated clinical work (NB 06) and dermoscopic work (ISIC 2020) must remain separate. Confirm with user whether to build a **Dermoscopic Conditional Notebook (ISIC 2020 `584` images + Benčević EfficientNet-B0 labeller + StyleGAN2-ADA `--cond=1`)** before or alongside NB 07 so mid-report `FR1/FR4/FR5` are 100% satisfied on dermoscopic data too.
3. **Notebook 07 — Downstream Classifier (`FR9`, `FR10`):**
   - Implement `src/classifier/` (EfficientNet-B0 or ResNet-50 from ImageNet weights).
   - Patient-level train/val/test split on real images (matching modality — never mix clinical & dermoscopic in one classifier without explicit domain labeling).
   - Train **Classifier A** (real-only) vs **Classifier B** (real + synthetic). Evaluate both on the **same real test set**.
4. **Notebook 08 — Fairness, Diversity & ITA Deviation (`FR8`, `FR10`, `FR11`):**
   - Run `src/evaluation/fairness.py` (per-ITA-bin sensitivity, specificity, ROC-AUC, light–dark gap).
   - Add **diversity metric** (e.g., pairwise LPIPS / MS-SSIM) for `FR8`.
   - Add **set-vs-predicted ITA deviation** check per bin for `FR11`.
5. **Notebook 09 — Blinded Clinical Review Export (`FR12`, `NFR4`):**
   - Run `src/evaluation/clinical_review.py` to export `100+` blinded `case_XXXX.png` images + `review_sheet.csv` for 3–4 clinicians (`≥ 70%` realism target).
6. **Cleanup & Final Submission:**
   - Rotate exposed DagsHub token in `notebooks/01_m500_inference.ipynb`, merge `experiment/m500-baseline` → `main`, compile Final Report (with NFR6 disclosure + Turnitin Appendices A & B) and defense slides.
