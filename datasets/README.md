# Dataset acquisition

## BDD100K detection pilot

Yu et al. collected labeled 720p driving clips, with a labeled keyframe per clip. The study uses the BDD100K official validation imagery as packaged in the pinned dgural FiftyOne mirror. The project follows the BDD100K dataset terms linked below. A mirror's BSD metadata for code does not replace the dataset license. Images, annotations and training weights remain local. [BDD100K paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.html) · [Official data terms](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) · [Pinned mirror](https://huggingface.co/datasets/dgural/bdd100k/tree/c2e7f266756bcd07b87f1a45a35937c8eac20241)

```text
python -m training.acquire_bdd
python -m training.prepare training/configs/bdd-pilot.json datasets/bdd-pilot
```

The preparation step excludes other lighting tags and takes 350/100/250 day and 350/100/250 night images for the local train/validation/test splits. It chooses one keyframe per filename prefix across all partitions to additionally exclude correlated prefix groups. The prefix is a conservative grouping proxy and has no independently verified drive identity semantics. The unique byte hashes cover exact duplicates. Multiple drives may still depict related places. Because all images come from the original validation release, this pilot does not produce an official BDD100K benchmark score.

Class names `motor` and `motorcycle` both map to motorcycle. Non-target categories are excluded. Absolute box coordinates are clamped to the decoded image dimensions and invalid boxes are removed. YOLO labels use normalized center/size coordinates and the offline evaluator receives the original-space boxes. Training and inference apply Ultralytics letterbox resizing. Six validation overlays can be viewed locally under `datasets/bdd-pilot/annotation_examples/`.

For an expanded experiment, obtain the official BDD100K train and validation images and matching Scalabel labels from the dataset provider where available. Set `sources` in a copy of the prep configuration to the train and validation paths and use that configuration directly with `training.prepare`. Assign training and checkpoint validation only from the source train data and evaluation from an independent labeled source split. [Official download description](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

## VisDrone2019 MOT

The VisDrone benchmark supplies aerial image sequences with per-frame vehicle IDs. The validation archive has seven clips and one annotated night clip. The original release offers academic benchmark access. The mirror and companion FiftyOne data describe non-commercial research use. Raw frames and derived clips in this project are kept local. During selection, the original UA-DETRAC host returned 403 and the BDD100K official MOT label locations checked were unavailable. VisDrone provided accessible identity annotations for the executed tracking comparison. [VisDrone release](https://github.com/VisDrone/VisDrone-Dataset) · [Tracking challenge paper](https://openaccess.thecvf.com/content_ICCVW_2019/papers/VISDrone/Wen_VisDrone-MOT2019_The_Vision_Meets_Drone_Multiple_Object_Tracking_Challenge_Results_ICCVW_2019_paper.pdf) · [VisDrone validation descriptions](https://docs.voxel51.com/dataset_zoo/datasets_hf/visdrone_mot.html)

```text
python -m training.acquire_visdrone
python -m scripts.make_demo runtime/visdrone-night.mp4 --sequence datasets/visdrone-mot/sequences/uav0000117_02622_v --frames 160 --fps 30
```

The acquisition command verifies the pinned archive SHA-256. The tracker evaluator merges vans into the car class and reports class-agnostic vehicle identity metrics. Its counting reference is computed from dataset boxes and IDs at a fixed virtual line using the same geometric rules. The data release includes no corresponding human crossing-event annotations.
