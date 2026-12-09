# Методы глубокого машинного обучения — лабораторные работы 1–4

Каждая работа — отдельная папка с ноутбуком и `requirements.txt`. Во всех работах нейросети реализованы на
PyTorch (ЛР1, ЛР2, ЛР4) или TensorFlow (ЛР3).

| № | Ноутбук | Тема | Фреймворк |
|---|---|---|---|
| 1 | `lab1_yolo/lab1_yolo.ipynb` | YOLO (Ultralytics): распознавание изображений и видео, сжатие изображения внутри модели, квантование (FP16, INT8 с калибровкой MinMax и Percentile), сравнение PyTorch, ONNX Runtime / TensorRT / OpenCV DNN, версия на C++ | PyTorch |
| 2 | `lab2_wine_kfold/lab2_wine_kfold.ipynb` | 5-fold кросс-валидация регрессионной сети на белых винах Wine Quality, Adam против SAM и ASAM, подбор ρ | PyTorch |
| 3 | `lab3_noisynet_cifar10c/lab3_noisynet_cifar10c.ipynb` | Noisy Net на CIFAR-10-C, сравнение с обычными Dense-слоями, Adam / обрезание по норме / AdamClip | TensorFlow |
| 4 | `lab4_vae_celeba/lab4_vae_celeba.ipynb` | свёрточный VAE для сжатия CelebA 128×128, 4 способа увеличения тензора, ZClip, кривые BPP → MS-SSIM / LPIPS / PSNR, сравнение с JPEG и WebP | PyTorch |

## Данные

| Работа | Что положить рядом с ноутбуком |
|---|---|
| ЛР1 | видео `traffic.mp4` (любое, у меня 1920×1080); веса YOLO и COCO128 Ultralytics скачивает сам |
| ЛР2 | `wine+quality.zip` |
| ЛР3 | папка `CIFAR-10-C` (распакованный `CIFAR-10-C.tar`) |
| ЛР4 | папка `celeba` с `img_align_celeba/` и `list_eval_partition.csv` (или `.txt`) |

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r lab1_yolo/requirements.txt jupyter
jupyter notebook
```

Для ЛР3 лучше отдельное окружение (TensorFlow). ЛР2 считается на CPU, для ЛР3 и ЛР4 нужна видеокарта.
