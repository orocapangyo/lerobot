# 과자 상자 YOLO 고해상도(HD) 재학습 작업 정리

기존 `224x224` 해상도 모델(`snack_yolo/snacks.pt`)의 분류 성능 한계를 개선하기 위해, 외장 USB 카메라로 고해상도 이미지를 새로 촬영·라벨링하고 재학습한 작업 내역입니다. 기존 원본 데이터(`image/`, `boxes.csv`, `dataset/`, `snacks.pt`)는 그대로 보존하고 별도 경로로 분리했습니다.

---

## 1. 환경 및 장치 정보

- **Python / YOLO 실행 환경**: `/home/hwang/miniforge3` (conda `base` 환경, `ultralytics 8.4.157`)
- **카메라 장치 확인**:
  - `source=0` (`/dev/video0`): 노트북 내장 카메라 (`Integrated Camera`)
  - `source=2` (`/dev/video2`): 외장 USB 카메라 (`USB2.0 PC CAMERA`)

---

## 2. 디렉토리 및 파일 구성

```text
opg_snack_sort_and_pick/
├── image/                          # 기존 224x224 원본 사진 (보존)
├── image_hd/                       # 신규 USB 카메라 고해상도 사진 (클래스별 55장, 총 220장)
│   ├── Kancho/
│   ├── Seereal/
│   ├── Chocosong/
│   └── Nothing/
├── README_hd.md                    # 본 작업 정리 문서
└── snack_yolo/
    ├── boxes.csv                   # 기존 224px 박스 좌표 (보존)
    ├── boxes_hd.csv                # 신규 고해상도 사진 박스 좌표 (33개 그룹)
    ├── capture.py                  # [신규] 카메라 5장 연속 촬영 및 마우스 ROI 라벨링 스크립트
    ├── prepare.py                  # [수정] 224px 고정 제한 제거(동적 해상도 지원) 및 --boxes 옵션 추가
    ├── dataset/                    # 기존 데이터셋 (보존)
    ├── dataset_hd/                 # 신규 고해상도 YOLO 데이터셋 (images, labels, data.yaml)
    ├── snacks.pt                   # 기존 224px 학습 모델 (보존)
    └── train_hd/
        └── weights/
            ├── best.pt             # 신규 고해상도 학습 최고 성능 가중치
            └── last.pt             # 마지막 에폭 가중치
```

### 주요 코드 변경 사항
1. **`snack_yolo/prepare.py`**
   - `read_photo()`에서 `(224, 224)` 고정 크기 검사를 제거해 카메라 원본 해상도를 그대로 사용하도록 수정했습니다.
   - 좌우 합성(`pair_*`) 시 오프셋 계산을 고정 `224` 대신 실제 타일 너비(`tile.shape[1]`) 누적 방식으로 변경했습니다.
   - `--boxes` 인자를 추가해 `boxes_hd.csv` 등 별도 라벨 파일을 지정할 수 있도록 했습니다.
2. **`snack_yolo/capture.py`** (신규 작성)
   - 클래스(`Kancho`, `Seereal`, `Chocosong`, `Nothing`)별로 5장 × 11그룹(총 55장)을 `SPACE` 키로 연속 촬영합니다.
   - `Nothing`을 제외한 클래스는 촬영 직후 마우스 드래그(`cv2.selectROI`)로 바운딩 박스를 지정하면 `boxes_hd.csv`에 자동 저장됩니다.
   - 이미 촬영 및 기록이 완료된 그룹은 건너뛰어 중단 후 재실행 시 이어서 촬영할 수 있습니다.

---

## 3. 단계별 실행 명령어

### ① 카메라 촬영 및 라벨링
```bash
/home/hwang/miniforge3/bin/python /home/hwang/ros2_ws/opg_snack_sort_and_pick/snack_yolo/capture.py --camera 2
```
- `SPACE`: 5장 연속 촬영 후 박스 지정 창 실행 (`ENTER`/`SPACE`로 확정, `C`로 취소 후 재촬영)
- `Q` / `ESC`: 진행 상황 저장 후 종료

### ② 고해상도 데이터셋 생성
```bash
/home/hwang/miniforge3/bin/python /home/hwang/ros2_ws/opg_snack_sort_and_pick/snack_yolo/prepare.py \
  --source /home/hwang/ros2_ws/opg_snack_sort_and_pick/image_hd \
  --boxes /home/hwang/ros2_ws/opg_snack_sort_and_pick/snack_yolo/boxes_hd.csv \
  --output /home/hwang/ros2_ws/opg_snack_sort_and_pick/snack_yolo/dataset_hd
```
- `dataset_hd/images/{train,val}`에 사진, `dataset_hd/labels/{train,val}`에 YOLO 형식 정답(`.txt`: `클래스ID 중심X 중심Y 너비 높이`)이 생성됩니다.

### ③ YOLO 재학습
```bash
/home/hwang/miniforge3/bin/yolo detect train \
  model=yolo26n.pt \
  data=/home/hwang/ros2_ws/opg_snack_sort_and_pick/snack_yolo/dataset_hd/data.yaml \
  project=/home/hwang/ros2_ws/opg_snack_sort_and_pick/snack_yolo \
  name=train_hd \
  epochs=35 imgsz=640 batch=16 degrees=75 hsv_h=0.008 close_mosaic=5
```
- `epochs=35`: 전체 데이터 35회 반복 학습
- `imgsz=640`: 입력 해상도 기준 640px
- `batch=16`: 한 번에 16장씩 학습
- `degrees=75`: ±75도 무작위 회전 증강
- `hsv_h=0.008`: 색조(Hue) 변화를 ±0.008로 제한해 포장지 고유 색상 유지
- `close_mosaic=5`: 마지막 5 에폭 동안 모자이크 증강을 끄고 정상 이미지로 마무리 학습

### ④ 실시간 카메라 추론 비교
- **신규 고해상도 모델 (`train_hd/weights/best.pt`)**:
  ```bash
  /home/hwang/miniforge3/bin/yolo detect predict \
    model=/home/hwang/ros2_ws/opg_snack_sort_and_pick/snack_yolo/train_hd/weights/best.pt \
    source=2 imgsz=640 conf=0.25 show=True save=False
  ```
- **이전 224px 모델 (`snacks.pt`)**:
  ```bash
  /home/hwang/miniforge3/bin/yolo detect predict \
    model=/home/hwang/ros2_ws/opg_snack_sort_and_pick/snack_yolo/snacks.pt \
    source=2 imgsz=224 conf=0.25 show=True save=False
  ```
- 주요 추론 파라미터:
  - `conf`: 화면에 표시할 최소 신뢰도 점수 (예: `0.25` = 25% 이상만 표시)
  - `iou`: 중복 박스 제거(NMS) 시 겹침 허용 비율

---

## 4. 기타 작업: 녹화 영상 `.webm` → `.mp4` 변환

`miniforge3` 환경에 `imageio-ffmpeg`를 설치해 `~/Videos/Screencasts/`의 녹화 영상을 H.264 `.mp4`로 변환했습니다. 원본 녹화 해상도가 홀수(`1285x1033`)여서 `libx264` 인코딩을 위해 짝수 패딩 필터(`1286x1034`)를 적용했습니다.

```bash
FFMPEG=$(/home/hwang/miniforge3/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
"$FFMPEG" -y -i ~/Videos/Screencasts/previous_model.webm -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v libx264 -pix_fmt yuv420p ~/Videos/Screencasts/previous_model.mp4
"$FFMPEG" -y -i ~/Videos/Screencasts/new_model.webm -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v libx264 -pix_fmt yuv420p ~/Videos/Screencasts/new_model.mp4
```

---

## 5. 한계점 및 추후 개선 방향

- 현재 `prepare.py`의 다중 객체 학습 데이터(`pair_*`)는 단일 과자 사진 2장을 좌우로 단순 연결(`np.hstack`)하여 생성하므로, **실제 화면에서 두 과자가 바짝 붙어 있거나 겹쳐 있는 경우** 인식률·신뢰도가 떨어질 수 있습니다.
- 이를 개선하려면 실제로 여러 과자를 붙여 놓고 촬영한 사진(15~30장)을 추가해 각 과자에 개별 바운딩 박스를 라벨링한 뒤 재학습하는 것이 가장 효과적입니다.

