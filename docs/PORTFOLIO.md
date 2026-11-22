# Portfolio and MSc interview notes

## CV bullet

- Built TrafficScope, an end-to-end vehicle detection, tracking and analytics platform with YOLO11n, ByteTrack, BoT-SORT, FastAPI, PostgreSQL and React. Validated a held-out BDD100K preprocessing study and measured HOTA and counting errors on seven VisDrone sequences.
- Fine-tuned YOLO11n on 700 labeled images with MLflow and evaluated it on 500 disjoint held-out images. On night data, CLAHE raised pretrained operating-point F1 from 0.397 to 0.419 while mAP@50:95 fell from 0.214 to 0.208.

## MSc supervisor introduction

TrafficScope connects timestamped video, a detector, multi-object tracking and directional traffic analytics to a React dashboard. The research question was whether enhancing dark images actually improves the detector. I compared the same checkpoint on the same held-out BDD100K images under four preprocessing settings. At night, CLAHE increased F1 at the selected confidence threshold. Macro AP was highest with the original images, and the lightweight fine-tune improved car AP and recall while performing poorly on rare classes. I then used annotated VisDrone identities to evaluate tracking and derived crossing errors from the full trajectories. The project gave me a way to discuss threshold choice, dataset imbalance, validation design and the operating costs of the application using reproducible evidence.

## Interview points

- Explain why paired resampling uses identical image indices in the baseline and enhancement conditions.
- Explain why micro F1 responds strongly to cars while macro AP gives each supported class the same weight.
- Explain why identity switches alone can favor a tracker that produces fewer detections, and how HOTA provides additional context.
- Explain how the worker recovers interrupted jobs and publishes database rows and downloadable artifacts consistently.
- Explain how a calibrated ground plane and independent time and distance references would support physical speed estimation.
