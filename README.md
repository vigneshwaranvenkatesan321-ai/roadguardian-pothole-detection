# RoadGuardian: pothole detection from road photos

RoadGuardian finds potholes in road photos and videos. It draws a box around each pothole and gives a confidence score. It uses a YOLO11s model trained on Indian road images.

![Example output with four potholes marked](results/demo_output.jpg)

## Contents

- [Status](#status)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Training settings](#training-settings)
- [Results on the test images](#results-on-the-test-images)
- [Training output files](#training-output-files)
- [Limits](#limits)
- [What is next](#what-is-next)
- [API](#api)
- [Files](#files)
- [Train again](#train-again-optional)
- [Tools used](#tools-used)
- [Credit](#credit)

## Status

| Part | State |
|---|---|
| Dataset preparation and checks | Done |
| Model training (100 epochs) | Done |
| Test on unseen images | Done |
| Web service for photos and videos | Done, first version |
| Better accuracy with larger images | Planned |
| Fine-tuning on our own local photos | Code is in the notebook. Not run yet, because we have no labelled local photos |

## Quick start

You need [Python 3.10 to 3.13](https://www.python.org/downloads/). On Windows, tick "Add python.exe to PATH" when you install it. A GPU is not needed. The first install downloads large files, so do it before your demo.

**1. Download the project.** On the GitHub page, click **Code**, then **Download ZIP**, and unzip it. On Windows, use a short folder path such as `C:\RoadGuardian`, because the install can fail in a very long one.

**2. Open a terminal in the unzipped folder** (the one that contains this README). On Windows, open the folder, type `cmd` in the address bar and press Enter.

**3. Install and start (Windows):**

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
cd service
..\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

**Mac or Linux:**

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cd service
../.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

**4. Open http://127.0.0.1:8000** and choose a photo from `demo_images`. Press Ctrl+C in the terminal to stop.

Next time, only the last two commands of step 3 are needed.

| Demo photo | Detections |
|---|---|
| `India_000043.jpg` | 4 (best one to show first) |
| `India_000067.jpg` | 2 |
| `India_000071.jpg` | 2 |
| `India_000054.jpg`, `India_000055.jpg` | 0. They contain potholes that the model misses, which shows its limits |

The web page takes photos. For videos, open http://127.0.0.1:8000/docs, choose `/detect/video`, then **Try it out**.

To test everything, run this in the `service` folder on Windows. It should end with `SERVICE OK`.

```
..\.venv\Scripts\python test_app.py ..\demo_images\India_000043.jpg
```

### If something goes wrong

| Problem | What to do |
|---|---|
| `python` is not recognized | Install Python again with "Add python.exe to PATH" ticked, then open a new terminal |
| Install stops with `No such file or directory` | The folder path is too long for Windows. Move the project to a short path such as `C:\RoadGuardian`, delete the `.venv` folder and run step 3 again |
| Port 8000 is already in use | Use `--port 8001` and open http://127.0.0.1:8001 |
| `Could not import module "app"` | Run the start command from inside the `service` folder |
| No potholes are marked | The model misses many potholes. Try `India_000043.jpg` to check that it works |

## How it works

1. **Dataset:** the India part of RDD2022, a public road damage dataset.
2. **Labels:** potholes (class `D40`) are converted from XML to YOLO format. Other damage types are ignored.
3. **Split:** about 70% train, 15% validation and 15% test. Photos that look alike stay in the same split. Most train photos without potholes are left out, to keep training balanced.
4. **Audit:** the script checks for missing labels, invalid boxes and duplicate files. All checks passed.
5. **Training:** the model learns from the train images. The validation images are used to choose the best epoch.
6. **Test:** the best model is scored on the test images.
7. **Service:** a FastAPI app takes a photo or video and returns pothole boxes and confidence.

| Split | Images | Pothole boxes |
|---|---|---|
| Train | 2112 | 2204 |
| Validation | 1080 | 511 |
| Test | 1080 | 472 |

The dataset itself is not in this repository because of its size. `prepare_dataset.py` downloads it.

## Training settings

| Setting | Value |
|---|---|
| Model | YOLO11s, starting from pretrained weights |
| Image size | 640 px |
| Epochs | 100. Early stopping after 20 epochs without improvement was on, but was not triggered |
| Batch size | Automatic (34 was chosen) |
| Optimizer | Automatic (AdamW with learning rate 0.002 was chosen) |
| Random seed | 42 |
| GPU | Tesla T4 on Google Colab |
| Training time | About 74 minutes |
| Software | Ultralytics 8.4.265 |

## Results on the test images

The test images were not used for training or for choosing the best epoch.

| Score | Value | Meaning |
|---|---|---|
| Precision | 0.463 | About 46 of 100 detections are real potholes |
| Recall | 0.394 | About 39 of 100 real potholes are found |
| mAP50 | 0.361 | Main overall score, from 0 to 1 |
| mAP50-95 | 0.130 | Stricter score that needs very exact boxes |

The confusion matrix below was made separately at confidence 0.25, the service's default. At that setting the model finds 179 potholes, misses 293 and gives 204 false alarms.

## Training output files

| File | What it shows |
|---|---|
| `models/best.pt` | The trained model (PyTorch). The service uses this file |
| `models/best.onnx` | The same model in ONNX format, for other tools |
| `results/evaluation_report.json` | Final test scores and dataset counts |
| `results/accuracy_log.csv` | Precision, recall, mAP50 and mAP50-95 on the validation images after each of the 100 epochs |
| `results/results.csv` | Full training log, including the losses and learning rate |
| `results/accuracy_curve.png` | Chart of the scores by epoch |
| `results/PR_curve.png` | Precision against recall on the test images |
| `results/confusion_matrix.png` | Correct, missed and false detections on the test images at confidence 0.25 |
| `results/training_config.yaml` | Every training setting |
| `results/data.yaml` | Dataset paths and the class name. The paths are from Colab |
| `results/demo_output.jpg` | Example output picture |
| `sample_predictions/` | Output pictures for 30 random photos, and `predictions.csv` with the boxes |
| `notebook/` | The Colab notebook with the full printed output of the run |

The model marked potholes in 3 of the 30 random photos. These photos were never used in training and have no published labels, so they show what the output looks like, not how accurate it is.

![Line chart of precision, recall, mAP50 and mAP50-95 over 100 epochs](results/accuracy_curve.png)

*Scores on the validation images after each epoch. They are still rising slowly at the end.*

![Precision-recall curve on the test images](results/PR_curve.png)

*Finding more potholes (higher recall) also brings more false alarms (lower precision).*

![Confusion matrix: 179 found, 293 missed, 204 false alarms](results/confusion_matrix.png)

*Pothole boxes on the 1080 test images at confidence 0.25.*

## Limits

- This is a first working version. It misses about 6 in 10 potholes, so it is not ready for real road safety use.
- Small and far-away potholes are the hardest.
- The dataset has no location data, so some photos of the same road may be in different splits. The real score may be a little lower.

## What is next

- **Larger image size:** planned. Potholes are small in the photos, so training at more than 640 px may find more of them.
- **Fine-tuning on local photos:** the code is ready in the notebook. It needs our own labelled photos.

## API

| Endpoint | What it does |
|---|---|
| `GET /` | Web page for photos |
| `GET /health` | Shows that the service is running, and the model's file name and class |
| `POST /detect/image` | Takes a photo and returns the boxes and confidence as JSON |
| `POST /detect/image/annotated` | Takes a photo and returns it as a JPEG with the boxes drawn |
| `POST /detect/video` | Takes a video and returns the frames with potholes. It checks one frame in every 10 by default. Change this with `every` |

Send the photo or video as a form field named `file`. The largest upload is 200 MB. All three `/detect` endpoints accept `conf`, the lowest confidence to report, from 0.01 to 1. The default is 0.25.

Response of `/detect/image` for `India_000043.jpg`:

```json
{
  "width": 720,
  "height": 720,
  "count": 4,
  "potholes": [
    {"box": [299.4, 497.0, 472.0, 542.4], "confidence": 0.5582},
    {"box": [494.5, 471.1, 588.0, 556.5], "confidence": 0.518},
    {"box": [197.0, 556.5, 278.4, 598.8], "confidence": 0.3348},
    {"box": [385.9, 461.6, 433.0, 489.8], "confidence": 0.2574}
  ]
}
```

Each box is left, top, right and bottom, in pixels.

## Files

```
README.md              this guide
requirements.txt       Python packages to install
prepare_dataset.py     downloads, converts, splits and checks the dataset
train_local.py         the same training on a computer with an NVIDIA GPU
notebook/              Colab training notebook
service/
  app.py               the detection service
  test_app.py          tests every endpoint
models/                trained model
results/               scores, logs, charts and settings
sample_predictions/    output on 30 random photos
demo_images/           5 test photos with labelled potholes, for trying the service
```

## Train again (optional)

**In Google Colab:** open [Colab](https://colab.research.google.com), upload the file in `notebook/`, choose Runtime > Change runtime type > GPU, then Runtime > Run all. It downloads the dataset by itself and saves the results in your Google Drive.

**On your own computer:** this needs an NVIDIA GPU and the [CUDA version of PyTorch](https://pytorch.org/get-started/locally/). The new model is saved in `training/final`.

```
python prepare_dataset.py --raw rdd2022-raw --out dataset
python train_local.py
```

**Fine-tuning on your own photos:** section 7 of the notebook does this. It needs labelled photos in YOLO format.

## Tools used

Python, Ultralytics YOLO11, PyTorch, OpenCV, FastAPI and Google Colab.

## Credit

Images and labels: [RDD2022, the multi-national Road Damage Dataset released through CRDDC 2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547). Model: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/).
