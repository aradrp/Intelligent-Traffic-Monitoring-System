# A Comparative Study of Image Enhancement for Vehicle Detection and Multi-Object Tracking in Low-Light Traffic Scenes

## Abstract

This study measures how three luminance transforms affect vehicle detection by YOLO11n and tracking by ByteTrack and BoT-SORT. The primary detection comparison uses the same COCO-pretrained checkpoint and 500 held-out BDD100K keyframes, balanced between day and night. At night, CLAHE increased F1 from 0.3970 to 0.4190 at confidence 0.25. Its mAP@50:95 was 0.2077 compared with 0.2143 for original images. Eight epochs of fine-tuning raised night F1 on unmodified inputs to 0.5552 and yielded mAP@50:95 of 0.1154. An independent VisDrone MOT pilot measured identity and counting performance on seven annotated clips. The results show that the preprocessing and checkpoint choice depends on the operating threshold, class coverage, latency budget and output metric.

## 1. Introduction and problem statement

Street lighting, headlights and sensor noise make exposure and local contrast vary inside the same nighttime image. An enhancement operation changes the pixel distribution presented to a learned detector. It may recover useful edges, suppress a misleading signal, or amplify irrelevant structure. The resulting detections feed an association algorithm, so gains and losses can propagate to identity continuity and crossing counts.

## 2. Research objectives

1. Measure the effect of global histogram equalization, CLAHE and gamma correction using a fixed detector and paired inputs.
2. Measure how a separately trained checkpoint changes threshold-based accuracy and COCO AP on the same held-out images.
3. Evaluate whether preprocessing and sampling choices affect identity continuity and line-crossing error in actual annotated sequences.
4. Record latency, memory and reproducibility metadata so the measured accuracy can inform a deployment choice.

The hypothesis is that some transforms can improve detection in low light, with effects dependent on the scene, checkpoint and tracker.

## 3. Background and related work

Global equalization redistributes intensity using the image histogram. Adaptive equalization estimates local mappings, and CLAHE limits histogram amplification before interpolating between tiles. Gamma correction applies a monotone pointwise mapping. The spatial equalization operations can alter local texture and amplify noise in nearly uniform regions. [Zuiderveld, Graphics Gems IV, 1994](https://doi.org/10.1016/B978-0-12-336156-1.50061-6)

BDD100K offers diverse driving scenes and a time-of-day label. VisDrone includes annotated vehicle identities under a different aerial viewpoint. The datasets allow separate detection and association measurements. [Yu et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.html) · [Wen et al., ICCV Workshops 2019](https://openaccess.thecvf.com/content_ICCVW_2019/papers/VISDrone/Wen_VisDrone-MOT2019_The_Vision_Meets_Drone_Multiple_Object_Tracking_Challenge_Results_ICCVW_2019_paper.pdf)

ByteTrack uses a second association step for lower-score detections. BoT-SORT extends association with a different state representation and supports motion compensation and appearance matching. The project evaluates the Ultralytics implementations under fixed settings with motion compensation and appearance re-identification disabled. HOTA combines detection and association accuracy across localization thresholds. [Zhang et al., ByteTrack](https://arxiv.org/abs/2110.06864) · [Aharon et al., BoT-SORT](https://arxiv.org/abs/2206.14651) · [Luiten et al., HOTA](https://arxiv.org/abs/2009.07736) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

## 4. Datasets

The detection pilot uses the pinned FiftyOne export of BDD100K's official validation data. Each original keyframe corresponds to one source clip. The local split selects at most one frame per filename prefix across all three partitions. Prefixes serve as a conservative grouping proxy. Image hashes detect exact duplicates. Training, checkpoint selection and the final held-out evaluation use disjoint groups. The original BDD100K evaluation server split has different semantics. [Dataset provenance and use terms](../datasets/README.md)

| Local split | Day images | Night images | Car boxes | Bus boxes | Truck boxes | Motorcycle boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 350 | 350 | 7,189 | 98 | 284 | 28 |
| Validation | 100 | 100 | 2,077 | 26 | 69 | 10 |
| Evaluation | 250 | 250 | 5,223 | 70 | 200 | 31 |

Night evaluation includes 2,339 cars, 13 buses, 58 trucks and seven motorcycles. The day/night label is supplied by the dataset. A nighttime image may contain strongly illuminated regions. Original boxes are clipped to image boundaries and mapped to four target classes. YOLO labels are normalized to image dimensions. The test manifest records original geometry and checksums.

The MOT pilot uses the first 160 consecutive frames in each of seven VisDrone2019 validation sequences. Six clips form the daytime comparison. The nighttime sequence `uav0000117_02622_v` contains 25 supported identities and 2,547 boxes in the evaluated excerpt. VisDrone vans are included as cars. Counts use a horizontal midline in each clip and trajectory-derived ground truth. [VisDrone release](https://github.com/VisDrone/VisDrone-Dataset) · [Sequence descriptions](https://docs.voxel51.com/dataset_zoo/datasets_hf/visdrone_mot.html)

## 5. Methodology

Raw mode passes pixels into the detector unchanged. The other methods convert 8-bit BGR to YCrCb, transform Y, retain Cr/Cb and convert back. Each transform preserves box geometry.

| Method | Implementation |
| --- | --- |
| Original | Identity transform |
| Global histogram equalization | Monotone intensity mapping based on the image-wide cumulative histogram |
| CLAHE | OpenCV luminance operation with an 8 × 8 tile grid and clip limit 2.0 |
| Gamma correction | 256-entry lookup table implementing round(255 × (Y / 255)^0.6) |

The numerical settings were fixed for both day and night and used again in the fine-tuned comparison. The primary run uses the official COCO-pretrained YOLO11n checkpoint. Each image is evaluated under all four methods. Method order is shuffled within each image using the fixed seed to reduce timing drift. The fine-tuning run starts from the same checkpoint and uses unmodified training images before the standard training augmentations.

## 6. System architecture

The application decodes timestamped frames, applies the selected luminance transform, runs YOLO11n, and passes the bounding boxes to a fresh tracker per job. A signed-distance calculation and hysteresis band identify transitions across a finite line segment. Job results combine database summaries and downloadable video, CSV and JSONL. The offline evaluator uses the same enhancement and detector modules. [Architecture and database](../docs/ARCHITECTURE.md)

## 7. Experimental setup

- **Detection.** Windows 11, RTX 4060 Laptop GPU, PyTorch 2.7.1+cu128, Ultralytics 8.3.230 and OpenCV 4.11.0. Evaluation uses FP32, batch one, square 640 px letterboxing, confidence floor 0.001 and NMS IoU 0.7. Each method is warmed up. Latency includes preprocessing and moving model outputs to the CPU in the detector stage, with synchronized CUDA timing.
- **Fine-tuning.** Eight epochs, 700 images, batch size 12, AdamW, seed 42, initial learning rate 0.001, cosine schedule with final fraction 0.1, AMP and recorded HSV and mosaic settings. MLflow records all epochs, the learning-rate schedule, configuration and the selected checkpoint. Epoch eight had the highest validation mAP@50:95 of 0.1624. The run took 112.7 seconds including startup and final checkpoint validation. [Training evidence](results/training.json)
- **Tracking.** The COCO-pretrained detector uses confidence floor 0.10 and the same 640 px resolution. Its outputs are shared by both trackers within a method and stride. TrackEval receives compact per-sequence IDs and vehicle box IoUs. Predictions mostly inside an ignore region are removed when they have no qualifying vehicle match. The stride-two experiment evaluates association on the subsampled timeline and crossing counts against the full trajectory reference. Frame positions use a nominal rate of 30 fps.
- **Validation.** The evidence generation checks dataset and checkpoint hashes, split coverage, the identity comparison support, and crossing error consistency. COCOeval independently recomputes AP from the stored boxes and scores. Repeated data preparation produced an identical manifest checksum. The report tables and plots regenerate from executed results. [Reproduction commands](README.md)

## 8. Evaluation metrics

COCO mAP@50 averages class AP at IoU 0.50. mAP@50:95 uses ten IoU thresholds from 0.50 through 0.95 and the COCO maximum of 100 detections per category per image. At confidence 0.25, precision, recall and micro F1 use one-to-one, confidence-ordered, same-class matching at IoU 0.50. A separate confusion matrix permits class substitutions at IoU 0.50. The bootstrap draws 2,000 paired resamples of images within each lighting stratum to estimate the 95% percentile interval for the change in micro F1. [COCO evaluation implementation](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

The tracking evaluation reports vehicle-only HOTA, IDF1, MOTA and identity switches. HOTA averages over the TrackEval localization thresholds. Pooling combines per-sequence sufficient statistics. Vehicle categories are considered in detection and count reporting. Correspondences for the MOT metrics are class agnostic. Counting MAE and RMSE use total crossing differences per clip. The JSON includes errors by class. Camera calibration and paired normally exposed reference images would be needed to evaluate physical speed and image restoration fidelity, respectively.

## 9. Quantitative results

### 9.1 Controlled preprocessing comparison

| Night preprocessing | Precision | Recall | F1 | mAP@50 | mAP@50:95 | Enhancement ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.7100 | 0.2755 | 0.3970 | 0.3053 | 0.2143 | 0.002 |
| Global equalization | 0.6294 | 0.2234 | 0.3298 | 0.2348 | 0.1575 | 2.567 |
| CLAHE | 0.6881 | 0.3012 | 0.4190 | 0.3025 | 0.2077 | 3.988 |
| Gamma | 0.6680 | 0.2739 | 0.3885 | 0.2673 | 0.1895 | 2.221 |

Night CLAHE increased recall by 2.57 percentage points while precision fell by 2.19 points. The paired F1 change was +2.20 points, with a 95% interval of +1.04 to +3.42 points. Its per-class AP increased for cars and trucks and decreased for buses and motorcycles. Global equalization reduced F1 by 6.72 points, with a paired interval of −8.94 to −4.63 points. Gamma's interval of −1.90 to +0.23 points covered zero.

In daytime, the original and CLAHE F1 values were 0.5501 and 0.5505. All three daytime F1 change intervals included zero. Night original car AP was 0.2056, compared with 0.3280 in daytime. The two original macro AP values were close, reflecting the influence of rare classes and their different sample supports.

![Measured mAP by method and lighting](figures/preprocessing.png)

![Paired F1 change intervals](figures/paired-f1.png)

### 9.2 Fine-tuned checkpoint

On original night images, fine-tuning raised recall from 0.2755 to 0.5180 and F1 from 0.3970 to 0.5552. Precision fell from 0.7100 to 0.5982. Car AP rose from 0.2056 to 0.3046 while macro AP fell from 0.2143 to 0.1154. Fine-tuned motorcycle AP was zero on both lighting subsets. Night bus and truck AP on raw input fell to 0.0702 and 0.0870. The eight-epoch training set is dominated by cars. The result is consistent with underrepresentation of rare classes, which requires a dedicated sampling or loss experiment to test as an explanation.

With the fine-tuned checkpoint, gamma gave the highest night mAP@50:95 of 0.1280 among its input variants. The original image gave its highest night F1. Mean detector time stayed near eight milliseconds for both checkpoints in this benchmark. The application defaults to the original COCO checkpoint for its measured macro AP and coverage across the target classes. [Full detection tables](TABLES.md) · [Fine-tuned results](results/detection-finetuned.json)

### 9.3 Tracking and counting

| Night method | ByteTrack HOTA | BoT-SORT HOTA | ByteTrack ID switches | BoT-SORT ID switches |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.3676 | 0.3706 | 15 | 16 |
| Global equalization | 0.3199 | 0.3284 | 11 | 10 |
| CLAHE | 0.3706 | 0.3639 | 9 | 12 |
| Gamma | 0.3704 | 0.3561 | 15 | 14 |

On the night clip, CLAHE with ByteTrack paired the largest HOTA for that tracker with IDF1 of 0.4512. BoT-SORT reached its largest night HOTA and IDF1 with original inputs, 0.3706 and 0.4417. For the raw daytime conditions, sequence-level HOTA standard deviation was about 0.178 for either tracker. This variation is large relative to the differences in the pooled tracker scores.

The full annotation trajectory reference counted five crossings on the night clip. Original stride-one inference predicted six with either tracker, so absolute error was one. Global equalization predicted three. With raw images and stride two, ByteTrack HOTA on the sampled night timeline was 0.3482, and four crossings were predicted. On the six daytime clips, raw stride-one count MAE and RMSE were 6.33 and 11.36 for either tracker. At stride two they were 7.17 and 11.67. The count reference uses the full annotated timeline for both strides. [Tracking evidence](results/tracking.json) · [Counting evidence](results/counting.json)

![VisDrone HOTA comparisons](figures/tracking.png)

### 9.4 Processing cost

On the primary night evaluation, mean decode, enhancement and inference together delivered 92.5 images/s for raw inputs and 67.6 images/s for CLAHE. The detector stage remained near 8.3 ms. Three transformed methods allocated an output buffer of 2.76 MB for each 1280 × 720 BGR frame. RSS snapshots with one output retained after warmup gave incremental retained memory of about 2.8–3.3 MB. These point samples do not bound transient allocations or GPU memory. MOT FPS includes JPEG decoding, enhancement, detection and association, with sequential method passes. An application playback export also includes drawing, encoding, output writes and startup. The Docker CPU smoke test processed the 160-frame clip at 13.84 FPS and verified H.264 byte-range playback. The timing scopes are distinct.

## 10. Qualitative results and failure cases

The reproducible diagnostic panel selection uses the largest positive and negative frame-level F1 changes for each transform among night frames with at least three targets. Cyan denotes reference boxes and amber denotes predictions at the operating threshold.

- **CLAHE improvement, `c3e067a4-535a9b93.jpg`.** Original input gave two true positives, three false positives and one miss. An original prediction spans much of the foreground vehicle hood. Under CLAHE that prediction disappears, and all three labeled vehicles match.
- **CLAHE failure, `b58aff80-4fd89ca0.jpg`.** One of four labeled vehicles matched on original input. All four were missed under CLAHE. A higher mean F1 for CLAHE can coexist with losses on individual frames.
- **Global equalization failure, `c3c78ded-3747f1c4.jpg`.** Three of six vehicle annotations matched on original input. The equalized panel shows prominent bright blocks in the sky and around a streetlight. It yielded no matches at the fixed threshold. Gamma yielded one match.

These examples characterize selected extremes. The full matched cohort supports the aggregate result. Generate local image panels with `python -m training.reporting` and inspect `runtime/research/qualitative/`.

## 11. Discussion

A preprocessing transform can improve decisions at the chosen cutoff and reduce performance averaged over classes and IoU thresholds. On the fixed night checkpoint, CLAHE's recall gain offset its extra false positives for micro F1. Its AP declined for buses and motorcycles, and macro AP fell by 0.65 percentage points. Global HE added processing time and lost measured night accuracy across the primary detection metrics. Its isolated positive cases indicate scene dependence.

Fine-tuning improved night car AP and operating-point recall in a short pilot. Changes in confidence calibration, class support and the fixed training schedule matter for interpretation. Similarly, a reduction in tracking ID switches can occur alongside lower HOTA when missed vehicle tracks reduce the opportunity for identity switches. Tracking and counting therefore require separate evaluation.

## 12. Limitations

- Detection evidence comes from a local, balanced pilot built from BDD100K validation data. Official test labels and verified trip IDs are outside the accessible pilot data.
- The test support of seven night motorcycles and 13 night buses makes class-averaged AP sensitive to a small number of detections. The training comparison uses a single seed and an eight-epoch budget.
- One night VisDrone excerpt limits sequence-level inference about night tracking. Dashcam and aerial conditions differ. Attribution to stationary roadside cameras would require further data.
- Counts derive from box anchors and source identities at an image midline. Independent manual crossing annotations and physical calibration would support stronger transport claims.
- Paired bootstrap intervals describe the selected frames and their grouping assumptions. They cover individual method contrasts without multiplicity adjustment. Performance and latency may vary on other devices and under different operating loads.

## 13. Future work

A full evaluation would use independent drive IDs, the intended official data partitions and more nighttime cameras. Repeated fine-tuning with class-balanced sampling could test how rare classes affect macro AP. An exposure classifier or adaptive enhancement policy would require settings selected on validation data and a fresh held-out comparison. Motion compensation, appearance re-identification and true frame timestamps are candidates for further controlled tracker experiments. Manual crossing ground truth would support event-level error analysis.

## 14. Conclusion

On the measured BDD100K night cohort, CLAHE improved operating-point F1, original pixels retained the highest macro AP for the pretrained detector, and global equalization reduced both. A short fine-tune substantially improved night recall and car AP but lost rare-class accuracy. Independent VisDrone comparisons showed that the effect of enhancement on identity metrics varied by tracker. The released workflow preserves these distinctions from raw predictions through the deployed dashboard.

## References

- Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. *Graphics Gems IV*, 474–485. [DOI](https://doi.org/10.1016/B978-0-12-336156-1.50061-6)
- Yu, F. et al. (2020). BDD100K. *CVPR*. [Paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.html)
- Wen, L. et al. (2019). VisDrone-MOT2019. *ICCV Workshops*. [Paper](https://openaccess.thecvf.com/content_ICCVW_2019/papers/VISDrone/Wen_VisDrone-MOT2019_The_Vision_Meets_Drone_Multiple_Object_Tracking_Challenge_Results_ICCVW_2019_paper.pdf)
- Zhang, Y. et al. (2022). ByteTrack. *ECCV*. [Paper](https://arxiv.org/abs/2110.06864)
- Aharon, N., Orfaig, R., and Bobrovsky, B.-Z. (2022). BoT-SORT. [Preprint](https://arxiv.org/abs/2206.14651)
- Luiten, J. et al. (2021). HOTA. *International Journal of Computer Vision*. [Paper](https://arxiv.org/abs/2009.07736)
- Ultralytics. YOLO11 documentation and versioned tracking API. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [v8.3.230 source](https://github.com/ultralytics/ultralytics/tree/v8.3.230)
