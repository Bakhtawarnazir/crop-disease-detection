# Crop Disease Detection: From Lab Images to Real-World Photos

**Question:** how well do deep-learning models trained on lab photos of potato and tomato leaves recognise the same diseases in real-world photos?

**Answer in one line:** the models reached up to **93.6%** accuracy on lab images, but on real-world photos their balanced accuracy fell to **16–26%**.

![Lab vs real-world accuracy](plantdoc_lab_vs_field.png)

## Results

| Model | Lab accuracy (13 classes) | Lab balanced accuracy (10 shared classes) | Real-world accuracy (PlantDoc) | Real-world balanced accuracy | Size |
| --- | --- | --- | --- | --- | --- |
| Baseline CNN | 90.5% | 91.4% | 17.6% | 16% | 4.8 MB |
| MobileNetV2 | 89.5% | 88.2% | 22.0% | 19% | 21.9 MB |
| ResNet50V2 | **93.6%** | **93.1%** | 21.3% | 19% | 210.7 MB |
| EfficientNetB0 | 92.1% | 91.1% | **26.7%** | **25.7%** | 29.1 MB |

- **Average drop** from lab to real-world balanced accuracy across the 4 models: **71.0 points**.
- **ResNet50V2 was best on lab images, but EfficientNetB0 was best on real-world photos**, at about one-seventh of ResNet50V2's size.
- **Even the small baseline CNN reached 90% in the lab.** Lab photos (one leaf, plain background) are much easier than real photos with several leaves, soil, shadows and changing light.
- **On lab images, Tomato Early Blight was the hardest class** (72% recall for EfficientNetB0); it is often confused with other tomato diseases that cause similar spots.

## Data

| Dataset | Use | Images |
| --- | --- | --- |
| [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) (potato and tomato classes) | Training and lab testing | 18,163 images, 13 classes; stratified 70/15/15 split: 12,714 train, 2,724 validation, 2,725 test |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) (Singh et al., 2020, CC BY 4.0) | Real-world testing only | 966 photos in the 10 classes shared with PlantVillage |

No PlantDoc photo was used for training. PlantDoc has no healthy-potato or Target Spot folder, so the lab-vs-real comparison uses the 10 classes both datasets share.

## Method

- **Models:** a baseline CNN trained from scratch, and MobileNetV2, ResNet50V2 and EfficientNetB0 with ImageNet weights.
- **Transfer learning:** 5 epochs training the new top layers (learning rate 1e-3), then 5 epochs fine-tuning the last 30 layers of the base model (learning rate 1e-5), with early stopping.
- **Input and augmentation:** 224×224 images; random flips, rotation, zoom, brightness and contrast.
- **Metrics:** accuracy, macro precision, recall and F1, confusion matrices, and balanced accuracy (the mean of per-class recall), so that classes with many photos cannot hide weak classes.

## Notebooks

| Notebook | What it does | Runtime |
| --- | --- | --- |
| `Crop_Disease_Detection_Research.ipynb` | Downloads PlantVillage, trains the 4 models, evaluates them on lab images | Google Colab, T4 GPU, about 1 hour |
| `PlantDoc_Field_Test.ipynb` | Tests the saved models on real-world PlantDoc photos, no retraining | Google Colab, CPU, about 10 minutes |

Run the first notebook before the second: the second one loads the trained models from Google Drive.

## Next steps

- Fine-tune the models on a small set of real-world photos and measure how much accuracy returns.
- Remove or segment the background so the models focus on the leaf.
- Collect and label field photos of potato and tomato leaves in Punjab, Pakistan.

## References

- Hughes, D. P. and Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.
- Mohanty, S. P., Hughes, D. P. and Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science.
- Singh, D. et al. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection.* CoDS-COMAD 2020. arXiv:1911.10317.

## Author

**Bakhtawar Nazir** · BS Computer Science · [GitHub](https://github.com/Bakhtawarnazir) · [Portfolio](https://bakhtawar-webdev.netlify.app)
