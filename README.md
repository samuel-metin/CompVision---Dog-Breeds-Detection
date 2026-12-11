# Dog Breed Detection with Faster R-CNN (Stanford Dogs)

A COCO-pretrained Faster R-CNN is partially fine-tuned to detect dogs and classify them into 4 groups of visually similar breeds.

Authors: Samuel METIN, Maxime APARICIO

Notebook: [projet_detection.ipynb](projet_detection.ipynb) ([open in Colab](https://colab.research.google.com/github/samuel-metin/CompVision---Dog-Breeds-Detection/blob/main/projet_detection.ipynb), GPU runtime).

## Problem

The pretrained Faster R-CNN has a single `dog` class among the COCO categories. It cannot tell breeds apart.
On a Boston bull image from the dataset, it outputs `dog` (0.99), plus a `horse` box (0.77) on the same animal and two `bench` boxes.

![COCO-pretrained Faster R-CNN output](results/pretrained_coco.png)

Stanford Dogs contains 120 breeds. We keep 16 breeds and merge them into 4 classes of visually close breeds:

| Class | Breeds | Images |
|---|---|---|
| Bull | Boston bull, French bulldog, pug, Brabancon griffon | 694 |
| Levrier (sighthound) | borzoi, Italian greyhound, whippet, Saluki | 720 |
| Retriever | flat-coated retriever, golden retriever, Labrador retriever, Chesapeake Bay retriever | 640 |
| Terrier | cairn, Australian terrier, Norfolk terrier, Norwich terrier | 750 |

## Method

- **Data.** 2,804 images with the original Stanford Dogs bounding boxes. Random split (seed 66): 2,244 train, 280 validation, 280 test.
- **Model.** `torchvision` `fasterrcnn_resnet50_fpn` with COCO weights (`FasterRCNN_ResNet50_FPN_Weights.DEFAULT`).
- **New head.** The box predictor is replaced by a `FastRCNNPredictor` with 5 outputs (4 classes + background).
- **Partial fine-tuning.** All parameters are frozen, then `layer4` of the ResNet-50 backbone and the ROI heads are unfrozen. The FPN and the RPN stay frozen.
- **Image size.** The model's internal transform resizes images with `min_size = 240` and `max_size = 260`.
- **Optimization.** SGD, learning rate 0.005, momentum 0.9, weight decay 0.0005, no scheduler. Batch size 64, 10 epochs.
- **Mixed precision.** `torch.amp.autocast` with a `GradScaler`.
- **Evaluation.** COCO bounding-box metrics computed with `pycocotools` on the test set.

## Results

COCO metrics on the 280 test images (IoU type: bbox, maxDets = 100 unless stated):

| Metric | Value |
|---|---|
| mAP @ IoU 0.50:0.95 | 0.672 |
| AP @ IoU 0.50 | 0.916 |
| AP @ IoU 0.75 | 0.783 |
| AP medium / large | 0.237 / 0.687 |
| AR @ maxDets 1 / 10 / 100 | 0.701 / 0.765 / 0.765 |
| AR medium / large | 0.350 / 0.777 |

COCO AP is computed per class and then averaged. A well-placed box with the wrong class counts as a false positive for the predicted class and a miss for the true class.
The test set contains no small objects (AP small = -1). AP on medium objects (0.237) is much lower than on large objects (0.687).

![Training and validation loss](results/loss_curve.png)

Test-set predictions (highest-scoring box only):

| ![](results/pred_bull_french_bulldog.png) | ![](results/pred_bull_griffon.png) | ![](results/pred_terrier_small.png) |
|---|---|---|
| French bulldog. True: Bull, predicted: Bull (1.00). | Griffon. True: Bull, predicted: Bull (0.93). | Small terrier far from the camera. True: Terrier, predicted: Terrier (0.88). |

Error case:

![Boston bull predicted as Retriever](results/pred_error.png)

A Boston bull puppy (true class: Bull) is predicted as Retriever. The box covers the dog. This single example does not show why the class is wrong.

## Run it

Open the notebook in Google Colab with a GPU runtime and run all cells. The first cells download Stanford Dogs images and annotations.

Dependencies: `torch`, `torchvision`, `pycocotools`, `opencv-python`, `matplotlib`.
