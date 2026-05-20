# Как подготовить YOLO11 под номерные знаки

Для качественного демо нужен не обычный COCO-вес, а модель, дообученная на класс `license_plate`.

## Минимальный путь

1. Собрать изображения машин с номерами.
2. Разметить прямоугольником сам номерной знак.
3. Сохранить датасет в YOLO-формате:

```text
datasets/license_plates/
  images/
    train/
    val/
  labels/
    train/
    val/
```

4. Создать `data.yaml`:

```yaml
path: datasets/license_plates
train: images/train
val: images/val
names:
  0: license_plate
```

5. Запустить обучение:

```bash
yolo detect train model=yolo11n.pt data=datasets/license_plates/data.yaml epochs=50 imgsz=640
```

6. После обучения скопировать лучший вес:

```bash
cp runs/detect/train/weights/best.pt weights/license_plate_yolo11.pt
```

Для MacBook Air M1 разумнее начинать с `yolo11n.pt`: это самая лёгкая модель в линейке и лучший кандидат для учебного прототипа.

