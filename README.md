# RoadGuardian: pothole detection from road photos

RoadGuardian finds potholes in road photos and videos. It draws a box around each pothole and gives a confidence score. It uses a YOLO11s model trained on Indian road images.

## Status

| Part | State |
|---|---|
| Dataset preparation and checks | Done |
| Model training (100 epochs) | Done |
| Test on unseen images | Done |
| Web service for photos and videos | Done, first version |
| Better accuracy with larger images | Next. Not part of the results below |
| Fine-tuning on our own local photos | Code is in the notebook. Not run yet, because we have no labelled local photos |

## How it works

1. **Dataset:** the India part of RDD2022, a public road damage dataset.
2. **Labels:** potholes (class `D40`) are converted from XML to YOLO format. Other damage types are ignored.
3. **Split:** about 70% train, 15% validation and 15% test. Photos that look alike stay in the same split. Most train photos without potholes are left out, to keep training balanced.
4. **Audit:** the script checks for missing labels, invalid boxes and duplicate files. All checks passed.
5. **Training:** YOLO11s, starting from pretrained weights, 100 epochs at 640 px on a Google Colab T4 GPU.
6. **Service:** a FastAPI app that takes a photo or video and returns pothole boxes and confidence.

| Split | Images | Pothole boxes |
|---|---|---|
| Train | 2112 | 2204 |
| Validation | 1080 | 511 |
| Test | 1080 | 472 |

## Results on the test images

The test images were not used for training or for choosing the best epoch.

| Score | Value | Meaning |
|---|---|---|
| Precision | 0.463 | About 46 of 100 detections are real potholes |
| Recall | 0.394 | About 39 of 100 real potholes are found |
| mAP50 | 0.361 | Main overall score, from 0 to 1 |
| mAP50-95 | 0.130 | Stricter score that needs very exact boxes |

`results/confusion_matrix.png` was made separately at confidence 0.25, the service's default. At that setting the model finds 179 potholes, misses 293 and gives 204 false alarms.

## Limits

- This is a first working version. It misses about 6 in 10 potholes, so it is not ready for real road safety use.
- Small and far-away potholes are the hardest.
- The dataset has no location data, so some photos of the same road may be in different splits. The real score may be a little lower.

## Files

| Path | What it is |
|---|---|
| `notebook/` | The Colab notebook, with its training output |
| `prepare_dataset.py` | Downloads, converts, splits and checks the dataset |
| `train_local.py` | The same training on a computer with an NVIDIA GPU |
| `service/app.py`, `service/test_app.py` | The detection service and its test |
| `models/best.pt`, `models/best.onnx` | The trained model in two formats |
| `results/` | Test report, training log, curves and settings |
| `sample_predictions/` | Model output on 30 randomly chosen photos that were never used in training |
| `demo_images/` | 5 test photos that contain labelled potholes, for trying the service |

The model marked potholes in 3 of the 30 random photos. These photos have no published labels, so they show what the output looks like, not how accurate it is.

## Run the service

You need Python 3.10 to 3.13. A GPU is not needed.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd service
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and choose a photo from `demo_images`. All the endpoints are listed at http://127.0.0.1:8000/docs.

To test every endpoint, run this in the `service` folder. It should end with `SERVICE OK`.

```
python test_app.py ..\demo_images\India_000043.jpg
```

## Train again (optional)

This needs an NVIDIA GPU and the CUDA version of PyTorch. The new model is saved in `training/final`.

```
python prepare_dataset.py --raw rdd2022-raw --out dataset
python train_local.py
```

## Credit

Images and labels: [RDD2022, the multi-national Road Damage Dataset released through CRDDC 2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547). Model: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/).
