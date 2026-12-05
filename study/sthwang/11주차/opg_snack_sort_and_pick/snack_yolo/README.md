# 과자 상자 YOLO 탐지

`snacks.pt`는 Kancho, Seereal, Chocosong의 위치를 예측하는 YOLO26n 가중치다. 한 화면에 여러 상자가 있으면 상자마다 이름, 신뢰도, 바운딩 박스를 출력한다. `Nothing` 폴더의 손, 휴대폰, 다른 포장지 등은 세 과자가 없는 배경 예시로 사용했다.

## 사진과 카메라에서 실행

아래 명령은 저장소 루트에서 실행한다. 학습에 사용한 버전은 `ultralytics==8.4.207`이다. 이 라이브러리가 없는 Python 환경에서는 먼저 `python -m pip install ultralytics==8.4.207`을 실행한다.

```bash
yolo detect predict model=project/snack_yolo/snacks.pt source=project/snack_yolo/kancho_seereal.jpg imgsz=224 conf=0.25 save=True
yolo detect predict model=project/snack_yolo/snacks.pt source=0 imgsz=224 conf=0.25 show=True save=False
```

첫 명령은 두 과자를 같은 배경에 합성한 예시를 탐지한다. 다른 사진은 `source`에 그 경로를 넣는다. 사진 결과는 명령이 출력하는 디렉터리에 저장된다. 카메라는 OpenCV 장치 번호를 `source`에 지정한다. Python에서 위치를 읽을 때는 다음과 같이 원본 사진의 픽셀 좌표를 얻는다.

```python
from ultralytics import YOLO

model = YOLO("project/snack_yolo/snacks.pt")
result = model.predict("photo.jpg", imgsz=224, conf=0.25)[0]
for box in result.boxes:
    print(result.names[int(box.cls.item())], box.conf.item(), box.xyxy[0].tolist())
```

좌표 순서는 왼쪽, 위, 오른쪽, 아래다. 탐지된 상자가 없으면 결과 목록은 비어 있다.

검증 세트에서 mAP50은 0.995, mAP50–95는 0.869였다. 신뢰도 기준 0.25에서 합성 검증 사진 12장 모두 두 과자의 클래스와 위치(IoU ≥ 0.5)가 맞았고 추가 탐지도 없었다. 두 제품을 함께 놓고 실제 촬영한 사진에서의 성능은 아직 측정하지 않았다.

## 데이터와 재학습

원본은 `project/image`의 224×224 사진 220장이다. `boxes.csv`에 같은 자세로 연속 촬영한 프레임 묶음별로 과자 상자의 픽셀 좌표를 기록했다. `prepare.py`는 이를 이미지별 YOLO 라벨로 변환한다. 각 과자의 두 자세를 검증용으로 남기고, 분할 후 같은 분할 안에서만 두 사진을 이어 붙여 복수 객체 예시를 추가한다. 생성 결과는 학습 241장(합성 60장 포함), 검증 51장(합성 12장 포함)이다.

```bash
python project/snack_yolo/prepare.py
yolo detect train model=yolo26n.pt data=project/snack_yolo/dataset/data.yaml epochs=35 imgsz=224 batch=16 degrees=75 hsv_h=0.008 close_mosaic=5
```

`boxes.csv` 좌표는 현재 원본 사진 전용이다. 두 제품을 함께 찍은 실제 사진을 추가할 때는 사진 속 대상 상자를 각각 라벨링한다. 클래스 ID는 Kancho 0, Seereal 1, Chocosong 2다. [Ultralytics 객체 탐지 라벨 형식](https://docs.ultralytics.com/datasets/detect/)
