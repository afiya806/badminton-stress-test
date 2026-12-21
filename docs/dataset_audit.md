# Dataset Audit — Badminton Shuttlecock Tracking

Audited: 2026-12-21. Datasets checked for use in (a) evaluating shuttlecock trackers and (b) doubles analysis.

**Rule: anything not confirmed from the primary source is marked UNVERIFIED. Do not treat UNVERIFIED items as fact.**

---

## Summary Table

| Dataset | Shuttle XY? | Court? | Pose? | Stroke labels? | Singles/Doubles | Footage | Licence | Accessible? | Usable for tracker eval? | Usable for doubles? |
|---|---|---|---|---|---|---|---|---|---|---|
| TrackNet (V1+V2) | Yes (per-frame) | No | No | No | Singles only | Broadcast + amateur | **No licence stated** | Likely yes (Google Drive / SharePoint) | **Yes** — primary candidate | No (singles only) |
| ShuttleSet | Landing only | Homography | No | Yes (18 classes) | Singles only | UNVERIFIED (likely broadcast) | MIT (code; data coverage UNVERIFIED) | Yes (GitHub) | **Partial** — landing coords, not in-flight | No (singles only) |
| ShuttleSet22 | Landing only | Homography | No | Yes (18 classes) | Singles only | UNVERIFIED (likely broadcast) | MIT (code; data coverage UNVERIFIED) | Yes (GitHub) | **Partial** — landing coords, not in-flight | No (singles only) |
| RacketVision (badminton) | Yes (per-frame) | No | Racket pose (5 kp) | No | UNVERIFIED | Broadcast (YouTube) | MIT (HF + GitHub; video rights UNVERIFIED) | Yes (Hugging Face, 7.54 GB) | **Yes** — strong candidate | UNVERIFIED |
| BFMD | UNVERIFIED (auto-generated) | No (semantic only) | UNVERIFIED (auto-generated) | Yes (12 classes) | Both (12S, 7D) | Broadcast (BWF YouTube) | **No licence / no download link** | **No** — not released | Blocked | Blocked |
| BadmintonDB | No (annotations only) | No | No | Yes (stroke types) | Singles only (9 matches) | Broadcast (YouTube links) | **No licence stated** | Annotations yes (GitHub); video via YouTube | **No** — no shuttle coordinates | No (singles only) |
| Dipner et al. | Yes (bbox) | No | No | No | UNVERIFIED (likely singles) | Stationary camera (not broadcast) | **No dataset licence** (code AGPL-3.0) | Yes (Google Drive, public folder) | **Partial** — non-broadcast, bbox not point | No (not broadcast badminton) |

---

## Detailed Notes

### 1. TrackNet / TrackNetV2 Dataset

**Source:** CoachAI project (NCTU/NYCU)
- Project page: https://inoliao.github.io/CoachAI
- Community notes: https://hackmd.io/@TUIK/rJkRW54cU
- Original paper: arXiv 1907.03698 (TrackNet, KDD 2019 workshop)
- TrackNetV2 paper: arXiv 1907.12888

**Download links:**
- TrackNet V1 (1 video): https://drive.google.com/uc?export=download&id=1ZgoGm5y3_fSwzWLBFe_4Zu4LnMMkUd0J
- TrackNetV2 (full set): https://nycu1-my.sharepoint.com/:u:/g/personal/tik_m365_nycu_edu_tw/EWisYhAiai9Ju7L-tQp0ykEBZJd9VQkKqsFrjcqqYIDP-g?e=S0AB1Z
- Code (NCTU GitLab): https://nol.cs.nctu.edu.tw:234/open-source/TrackNet (DNS failed from our environment — UNVERIFIED if still up)

**Accessibility:** Google Drive link returned HTTP 200. SharePoint link not tested but reported working in community notes. NCTU GitLab DNS resolution failed.

**Licence:** No licence or terms-of-use statement found on the project page, HackMD notes, or any associated page. The readme.docx shipped with the download was not checked. **UNVERIFIED.**

**Size:**
- V1: 1 video (2018 Indonesia Open Final, TAI Tzu Ying vs CHEN YuFei), 18,242 frames, 1280×720, 30 fps
- V2: ~78,200 frames across 23 professional match videos + 3 amateur videos. Test set adds ~12,658 frames from 3 additional professional matches. Total ~26 videos.
- File size on disk: UNVERIFIED

**Annotations:** Per-frame CSV: Frame, Visibility (0/1), X, Y (shuttle centre coordinates). Rally-level trajectory CSVs in ball_trajectory/ folders. No court annotations, no player pose, no stroke labels.

**Note on visibility encoding:** Paper says NaN for invisible frames; HackMD says 0,0. Check actual CSVs.

**Footage:** Singles only. Broadcast (professional matches, mostly BWF events). 3 amateur videos also included. Unrelated frames (commercials, replays) are screened out.

**Redistribution:** No terms stated. Source footage is broadcast video — redistribution rights UNVERIFIED.

---

### 2. ShuttleSet

**Source:** Wei-Yao Wang et al. (CoachAI project)
- Repository: https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet
- Note: standalone repos (github.com/wywyWang/ShuttleSet, /ShuttleSet22) return 404.

**Accessibility:** Repository returns HTTP 200. Data files in repo.

**Licence:** Repository-level MIT licence: "Copyright (c) 2022 Wei-Yao Wang." Whether MIT covers the data (not just code) is UNVERIFIED. No separate data licence stated.

**Size:** 104 sets, 3,685 rallies, 36,492 strokes, 44 matches (2018–2021), 27 players.

**Annotations:** Per-shot CSV with: shot type (18 classes), aroundhead, backhand, landing_height, landing_area, landing_x/y, player/opponent location (x, y, area), getpoint_player, lose_reason. Homography matrix + 4 court corner coordinates in homography.csv.

**Shuttle position:** Landing (destination) coordinates only — **not in-flight tracking**. Not suitable as primary tracker evaluation data.

**Footage:** Singles only (men's and women's). Source UNVERIFIED but likely broadcast.

---

### 3. ShuttleSet22

**Source:** Wei-Yao Wang et al.
- Repository: https://github.com/wywyWang/CoachAI-Projects/tree/main/CoachAI-Challenge-IJCAI2023/ShuttleSet22

**Accessibility:** HTTP 200.

**Licence:** Same MIT as ShuttleSet (same repo). Data coverage UNVERIFIED.

**Size:** 33,612 strokes, 3,992 rallies (train 30,172/2,888; val 1,400/450; test 2,040/654). 2022 season, 35 players.

**Annotations:** Same schema as ShuttleSet (18 shot types, landing coordinates, homography).

**Shuttle position:** Landing only — same limitation as ShuttleSet.

**Footage:** Singles only. Source UNVERIFIED.

---

### 4. RacketVision (Badminton Partition)

**Source:** Linfeng Dong et al.
- Paper: arXiv 2511.17045 (AAAI 2026 Oral)
- Code: https://github.com/OrcustD/RacketVision
- Data: https://huggingface.co/datasets/linfeng302/RacketVision

**Accessibility:** Hugging Face dataset is public, no gating. Download command: `hf download linfeng302/RacketVision --repo-type dataset --local-dir source/data`. Total 7.54 GB (all sports).

**Licence:** MIT on both Hugging Face metadata and GitHub README. Full MIT text not independently checked. **Whether MIT covers the underlying video footage is UNVERIFIED** — videos come from professional YouTube broadcasts.

**Size (badminton partition):** 461 clips, ~114,753 frames, ~4,592 seconds. Ball annotations: ~23,003. Racket annotations: ~10,578.

**Annotations:**
- Ball position: per-frame ball coordinates (for ball tracking task)
- Racket pose: bounding box + 5 keypoints per racket
- Ball trajectory forecasting labels
- No court annotations, no stroke/shot-type labels mentioned

**Footage:** Professional broadcast from YouTube. Clips are 5–10 second segments where the ball is actively in play. Singles vs doubles: UNVERIFIED.

**Redistribution:** No explicit restrictions stated. MIT applies to code and annotations. Video footage rights UNVERIFIED (source is YouTube broadcasts).

**Note:** Local preprocessing needed — frames and median.npz must be regenerated from videos.

---

### 5. BFMD (Badminton Full-Match Dense Dataset)

**Source:** Ning Ding, Keisuke Fujii, Toru Tamaki (Nagoya Institute of Technology / Nagoya University)
- Paper: arXiv 2603.25533 (CVSports 2026)

**Accessibility:** ⛔ **NO DOWNLOAD LINK PROVIDED.** The paper contains no GitHub, Zenodo, Hugging Face, or project-page link. The only data-source URL is the BWF YouTube channel (https://www.youtube.com/c/bwftv).

**Licence:** No dataset licence stated anywhere in the paper. Paper licence is arXiv non-exclusive distribution (covers paper only).

**Size:** 19 matches (12 singles, 7 doubles), 20.32 hours total, 1,687 rallies, 795 replays, 52 Hawk-Eye challenges, 16,751 hit events.

**Annotations:**
- Hit events with shot type (12 classes: serve, long serve, smash, clear, drop, push, net shot, net kill, lift, drive, block, press)
- Dense shot captions (GPT-4.1 drafted, human-verified by 3+ annotators)
- Match segments: rallies, replays, Hawk-Eye challenges
- **Auto-generated (UNVERIFIED if released):** shuttle trajectories (TrackNetV2), player bboxes (YOLOX + OC-SORT), pose keypoints (MMPose)
- Court: semantic only (forecourt/mid-court/backcourt), no pixel coordinates

**Footage:** Broadcast (BWF World Tour Super 1000 events). **Both singles (12) and doubles (7)** — the only dataset with doubles coverage, but it's not released.

**Redistribution:** UNVERIFIED. Footage is third-party BWF broadcast video.

**STATUS: BLOCKED** — dataset not publicly available.

---

### 6. BadmintonDB

**Source:** Published at ACM MMSports 2022 (DOI: 10.1145/3552437.3555696)
- Repository: https://github.com/kwban/badminton-db

**Accessibility:** Repo returns HTTP 200. Contains annotation files only (EAF + JSON format). Videos must be fetched from YouTube (9 URLs listed in README).

**Licence:** ⚠️ **No licence file, no licence text in README, no sidebar licence.** Terms completely UNVERIFIED.

**Size:** 9 matches, 9,671 strokes. Very small — noted in literature as covering only one matchup (Ginting vs Momota).

**Annotations:**
- Stroke-level: stroke type, timing (begin/end), player identity
- Point-level: score, won/lost, cause
- Match structure: rally, visibility, errors, camera view
- Service-receive locations (symbolic, e.g., "T1P1S: T2P1R")
- **No shuttle coordinates, no bounding boxes, no pose, no pixel-level annotations**

**Footage:** Singles only (men's singles, all Ginting vs Momota). Broadcast (2018 Indonesia Open, BWF YouTube).

**Redistribution:** UNVERIFIED. No terms stated.

**STATUS: NOT USABLE for tracker evaluation** — no shuttle position data.

---

### 7. Dipner et al. — One-Shot Badminton Shuttle Detection

**Source:** ETH Zurich, Robotic Systems Lab
- Paper: arXiv 2603.06691
- Code: https://github.com/leggedrobotics/shuttle_detection (AGPL-3.0)
- Dataset: https://drive.google.com/drive/folders/1neBfC7-Fp-l53muxZiIbIET6lYH5xv9s?usp=sharing
- Project page: https://sites.google.com/leggedrobotics.com/shuttlecockfinder (not fetched)

**Accessibility:** Google Drive folder returns HTTP 200, readable without sign-in. 35 subfolders by location and difficulty. GitHub repo public (9 stars).

**Licence:** ⚠️ **No dataset licence found** — not in the paper, not in the Drive folder, not in the repo README. Code is AGPL-3.0 (due to Ultralytics YOLOv8 dependency). Paper licence is arXiv non-exclusive distribution.

**Size:** 20,510 frames. 11 backgrounds across 5 locations. Difficulty: 15,085 easy (73.5%), 4,594 medium (22.4%), 831 hard (4.1%). Camera: Basler acA1920-144uc, 60 fps, 1920×1200. File size: UNVERIFIED.

**Annotations:** Bounding box around shuttlecock (YOLO format). Difficulty tag per frame (easy/medium/hard). Semi-automatic labels (background subtraction + YOLOX-seg), manually reviewed. **No trajectory, no court, no pose, no stroke labels.**

**Footage:** ⚠️ **Stationary camera, not broadcast.** Indoor/outdoor locations (CAB, GLC, ML, Ticino, Uetlibergstrasse). Designed for robot vision, not sports broadcast analysis. Singles vs doubles: UNVERIFIED (paper says "the opponent" singular).

**Redistribution:** UNVERIFIED. Contact William Talbot (wtalbot@ethz.ch) for dataset terms. COCO-derived subsets (coco_train_easy, coco_val_easy) bring in COCO terms (not checked).

---

## Usability Assessment

### (a) Evaluating Shuttlecock Trackers

**Usable now:**
1. **TrackNet V2 dataset** — Best candidate. Per-frame shuttle XY across ~78K frames of broadcast badminton. No explicit licence but widely used in literature. Download appears accessible.
2. **RacketVision (badminton)** — Strong candidate. Per-frame ball coordinates, 461 clips, MIT licence on annotations. Need to verify singles/doubles split and regenerate frames locally.

**Partially usable:**
3. **ShuttleSet / ShuttleSet22** — Landing coordinates only (not in-flight). Useful for endpoint evaluation but not frame-level tracking.
4. **Dipner et al.** — Bbox annotations, but stationary-camera footage (not broadcast). Different domain than typical shuttle tracking papers. No licence.

**Not usable:**
5. **BadmintonDB** — No shuttle position data at all.
6. **BFMD** — Not released.

### (b) Doubles Analysis

**Blocked.** No dataset with both shuttle tracking annotations AND doubles footage is currently accessible:
- BFMD has 7 doubles matches but is not released.
- All other datasets are singles-only or unverified on this point.
- RacketVision's singles/doubles split is UNVERIFIED — worth checking.

**Recommendation:** Contact the BFMD authors (Ning Ding, Nagoya Institute of Technology) about data release timeline. Check RacketVision's badminton clips for any doubles content. As a fallback, doubles analysis may need to work with ShuttleSet-style tactical data (no tracking) or require annotating doubles footage ourselves (out of scope per project rules).
