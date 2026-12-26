# U-Net Land Cover

Land cover segmentation of aerial images with U-Net models in TensorFlow and Keras.

## Results

Each picture shows the photo on top and the ResNet-34 model's prediction below.

<p>
  <img src="results/1.webp" width="260" alt="Farmland and forest" />
  <img src="results/2.webp" width="260" alt="Village and fields" />
  <img src="results/3.webp" width="260" alt="Crossroads" />
  <img src="results/4.webp" width="260" alt="Forest edge" />
  <img src="results/5.webp" width="260" alt="Motorway" />
  <img src="results/6.webp" width="260" alt="River" />
</p>

| Notebook | Backbone | Classes | Patch size | Mean IoU on the test split |
|---|---|---|---|---|
| `FurtherTraining/trainResNet_34Backbone.ipynb` | ResNet-34 | 5 | 256 | 0.675 |
| `TestModels/testResNet_34Backbone.ipynb` | ResNet-34 | 5 | 256 | 0.670 |
| `TestModels/testVgg_19Backbone.ipynb` | VGG-19 | 4 | 128 | 0.850 |

The VGG-19 model was an earlier experiment on different data with fewer classes, so its score can't be compared directly with the others. The two ResNet-34 runs use different batches of the data, and its best validation IoU score while training was 0.738.

## How it works

1. The large images are scaled and augmented.
2. They are cut into 256 × 256 patches, the less useful patches are filtered out, and the rest are split into batches.
3. U-Nets with pretrained backbones (ResNet-34, VGG-19 and Inception V3) learn the land cover classes, using Dice and focal loss.
4. Whole images are predicted patch by patch, and the overlaps are blended smoothly so no seams show.

## Files

| Path | What it holds |
|---|---|
| `Utility/` | Cutting, filtering, scaling, augmenting and splitting the images |
| `multiUnet.ipynb` | U-Net built from scratch |
| `Segmentation_Models.ipynb` | First experiments with pretrained backbones |
| `FurtherTraining/` | Longer training runs |
| `TestModels/` | Scores and predictions on whole images |
| `smooth_tiled_predictions.py` | Smooth blending, from [Vooban](https://github.com/Vooban/Smoothly-Blend-Image-Patches) |

## Built with

TensorFlow, Keras, [Segmentation Models](https://github.com/qubvel/segmentation_models), OpenCV and NumPy.

The dataset and trained weights are not included in this repo.
