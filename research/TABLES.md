# Measured result tables

All values are generated from recorded JSON evidence.

## Detection

| Model | Light | Method | mAP50 | mAP50:95 | Precision | Recall | F1 | ΔF1 95% CI (pp) | Enhance ms | Inference ms | Images/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO-pretrained YOLO11n | night | Original | 0.3053 | 0.2143 | 0.7100 | 0.2755 | 0.3970 | +0.00 to +0.00 | 0.002 | 8.33 | 92.5 |
| COCO-pretrained YOLO11n | night | Global equalization | 0.2348 | 0.1575 | 0.6294 | 0.2234 | 0.3298 | -8.94 to -4.63 | 2.567 | 8.33 | 74.8 |
| COCO-pretrained YOLO11n | night | CLAHE | 0.3025 | 0.2077 | 0.6881 | 0.3012 | 0.4190 | +1.04 to +3.42 | 3.988 | 8.34 | 67.6 |
| COCO-pretrained YOLO11n | night | Gamma | 0.2673 | 0.1895 | 0.6680 | 0.2739 | 0.3885 | -1.90 to +0.23 | 2.221 | 8.31 | 76.9 |
| COCO-pretrained YOLO11n | daytime | Original | 0.3195 | 0.2138 | 0.7665 | 0.4290 | 0.5501 | +0.00 to +0.00 | 0.002 | 8.28 | 90.7 |
| COCO-pretrained YOLO11n | daytime | Global equalization | 0.3165 | 0.2159 | 0.7486 | 0.4322 | 0.5481 | -1.03 to +0.62 | 2.485 | 8.23 | 74.3 |
| COCO-pretrained YOLO11n | daytime | CLAHE | 0.3253 | 0.2173 | 0.7520 | 0.4342 | 0.5505 | -0.71 to +0.78 | 3.891 | 8.35 | 66.7 |
| COCO-pretrained YOLO11n | daytime | Gamma | 0.3131 | 0.2130 | 0.7739 | 0.4252 | 0.5488 | -0.70 to +0.46 | 2.226 | 8.26 | 75.6 |
| BDD100K-pilot fine-tuned YOLO11n | night | Original | 0.2000 | 0.1154 | 0.5982 | 0.5180 | 0.5552 | +0.00 to +0.00 | 0.002 | 8.92 | 89.0 |
| BDD100K-pilot fine-tuned YOLO11n | night | Global equalization | 0.1787 | 0.1045 | 0.5930 | 0.3852 | 0.4670 | -10.95 to -6.80 | 2.602 | 8.91 | 72.3 |
| BDD100K-pilot fine-tuned YOLO11n | night | CLAHE | 0.1995 | 0.1163 | 0.5681 | 0.5209 | 0.5435 | -2.50 to +0.11 | 4.152 | 9.18 | 63.9 |
| BDD100K-pilot fine-tuned YOLO11n | night | Gamma | 0.2127 | 0.1280 | 0.5909 | 0.5176 | 0.5518 | -1.22 to +0.58 | 2.239 | 9.13 | 73.1 |
| BDD100K-pilot fine-tuned YOLO11n | daytime | Original | 0.2330 | 0.1511 | 0.6681 | 0.5092 | 0.5779 | +0.00 to +0.00 | 0.002 | 8.72 | 89.4 |
| BDD100K-pilot fine-tuned YOLO11n | daytime | Global equalization | 0.2270 | 0.1459 | 0.6618 | 0.5008 | 0.5702 | -1.65 to +0.07 | 2.444 | 8.89 | 72.5 |
| BDD100K-pilot fine-tuned YOLO11n | daytime | CLAHE | 0.2281 | 0.1467 | 0.6559 | 0.5050 | 0.5706 | -1.48 to +0.03 | 3.933 | 8.97 | 65.0 |
| BDD100K-pilot fine-tuned YOLO11n | daytime | Gamma | 0.2268 | 0.1454 | 0.6772 | 0.5092 | 0.5813 | -0.24 to +0.97 | 2.162 | 8.84 | 74.3 |

### COCO AP by class

| Model | Lighting | Method | Car | Bus | Truck | Motorcycle |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| COCO-pretrained YOLO11n | night | Original | 0.2056 | 0.3115 | 0.1153 | 0.2247 |
| COCO-pretrained YOLO11n | night | Global equalization | 0.1531 | 0.2378 | 0.0807 | 0.1582 |
| COCO-pretrained YOLO11n | night | CLAHE | 0.2152 | 0.2896 | 0.1430 | 0.1832 |
| COCO-pretrained YOLO11n | night | Gamma | 0.1969 | 0.2968 | 0.1111 | 0.1532 |
| COCO-pretrained YOLO11n | daytime | Original | 0.3280 | 0.3712 | 0.0902 | 0.0656 |
| COCO-pretrained YOLO11n | daytime | Global equalization | 0.3259 | 0.3550 | 0.1093 | 0.0733 |
| COCO-pretrained YOLO11n | daytime | CLAHE | 0.3304 | 0.3511 | 0.1028 | 0.0847 |
| COCO-pretrained YOLO11n | daytime | Gamma | 0.3273 | 0.3757 | 0.0944 | 0.0545 |
| BDD100K-pilot fine-tuned YOLO11n | night | Original | 0.3046 | 0.0702 | 0.0870 | 0.0000 |
| BDD100K-pilot fine-tuned YOLO11n | night | Global equalization | 0.2333 | 0.1242 | 0.0604 | 0.0000 |
| BDD100K-pilot fine-tuned YOLO11n | night | CLAHE | 0.2971 | 0.0770 | 0.0912 | 0.0000 |
| BDD100K-pilot fine-tuned YOLO11n | night | Gamma | 0.2987 | 0.1121 | 0.1011 | 0.0000 |
| BDD100K-pilot fine-tuned YOLO11n | daytime | Original | 0.3474 | 0.2205 | 0.0365 | 0.0000 |
| BDD100K-pilot fine-tuned YOLO11n | daytime | Global equalization | 0.3388 | 0.2111 | 0.0335 | 0.0000 |
| BDD100K-pilot fine-tuned YOLO11n | daytime | CLAHE | 0.3426 | 0.2101 | 0.0340 | 0.0000 |
| BDD100K-pilot fine-tuned YOLO11n | daytime | Gamma | 0.3460 | 0.1991 | 0.0365 | 0.0000 |

## Tracking and counting

| Lighting | Method | Tracker | Stride | Sequences | HOTA | IDF1 | MOTA | ID switches | Pipeline FPS | Count MAE | Count RMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| daytime | Original | bytetrack | 1 | 6 | 0.3291 | 0.3127 | 0.1660 | 46 | 27.6 | 6.33 | 11.36 |
| daytime | Original | botsort | 1 | 6 | 0.3330 | 0.3127 | 0.1665 | 45 | 27.7 | 6.33 | 11.36 |
| daytime | Original | bytetrack | 2 | 6 | 0.3114 | 0.2982 | 0.1664 | 38 | 53.6 | 7.17 | 11.67 |
| daytime | Original | botsort | 2 | 6 | 0.3248 | 0.3066 | 0.1690 | 34 | 53.8 | 7.17 | 11.67 |
| daytime | Global equalization | bytetrack | 1 | 6 | 0.3215 | 0.3144 | 0.1589 | 39 | 41.8 | 6.50 | 11.13 |
| daytime | Global equalization | botsort | 1 | 6 | 0.3299 | 0.3199 | 0.1579 | 32 | 41.9 | 6.33 | 11.03 |
| daytime | CLAHE | bytetrack | 1 | 6 | 0.3319 | 0.3230 | 0.1764 | 56 | 36.6 | 6.50 | 11.14 |
| daytime | CLAHE | botsort | 1 | 6 | 0.3432 | 0.3355 | 0.1805 | 37 | 36.7 | 6.33 | 11.05 |
| daytime | Gamma | bytetrack | 1 | 6 | 0.3254 | 0.3078 | 0.1676 | 44 | 43.0 | 6.50 | 11.44 |
| daytime | Gamma | botsort | 1 | 6 | 0.3303 | 0.3068 | 0.1703 | 40 | 42.9 | 6.33 | 11.36 |
| night | Original | bytetrack | 1 | 1 | 0.3676 | 0.4408 | 0.2709 | 15 | 43.0 | 1.00 | 1.00 |
| night | Original | botsort | 1 | 1 | 0.3706 | 0.4417 | 0.2709 | 16 | 43.1 | 1.00 | 1.00 |
| night | Original | bytetrack | 2 | 1 | 0.3482 | 0.4303 | 0.3142 | 10 | 34.1 | 1.00 | 1.00 |
| night | Original | botsort | 2 | 1 | 0.3458 | 0.4187 | 0.3110 | 11 | 34.3 | 1.00 | 1.00 |
| night | Global equalization | bytetrack | 1 | 1 | 0.3199 | 0.3837 | 0.2324 | 11 | 21.7 | 2.00 | 2.00 |
| night | Global equalization | botsort | 1 | 1 | 0.3284 | 0.3971 | 0.2273 | 10 | 21.8 | 2.00 | 2.00 |
| night | CLAHE | bytetrack | 1 | 1 | 0.3706 | 0.4512 | 0.2827 | 9 | 18.8 | 1.00 | 1.00 |
| night | CLAHE | botsort | 1 | 1 | 0.3639 | 0.4355 | 0.2740 | 12 | 18.8 | 1.00 | 1.00 |
| night | Gamma | bytetrack | 1 | 1 | 0.3704 | 0.4515 | 0.2945 | 15 | 24.1 | 1.00 | 1.00 |
| night | Gamma | botsort | 1 | 1 | 0.3561 | 0.4290 | 0.2894 | 14 | 24.2 | 1.00 | 1.00 |
