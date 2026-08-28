# Local Video Person & Dog Detector

Fully local video detection tool: video upload → YOLOv8 person + dog detection →
har detection ki short description local LLM (Ollama) se.
**No cloud API, sab kuch aapke machine par chalta hai.**

## Kaise kaam karta hai

1. Aap ek video upload karte ho (web UI se)
2. Tool video ko frames me todta hai (har N second par ek frame)
3. Har frame par **YOLOv8** chalta hai (local, offline model) jo persons aur/ya dogs detect karta hai
   (aap sidebar se choose kar sakte ho ki dono detect karne hain ya sirf ek)
4. Har detected object ka crop nikal ke **local LLM (Ollama + LLaVA)** ko bheja jata hai
   jo uska short description deta hai — person ke liye kapde/umar/features, dog ke liye breed/color/size
5. Result web UI me tabs me dikhta hai: Persons, Dogs, aur All — thumbnail, timestamp, confidence, description

## Better accuracy ke liye settings (naya)

- **Model size**: sidebar se `yolov8n` (fastest) se `yolov8l` (most accurate) tak choose karein.
  Achhi detail chahiye to `yolov8s` ya `yolov8m` use karein.
- **IOU threshold**: duplicate/overlapping boxes kam karne ke liye badhayein.
- **Upscale small crops**: chhote/door ke detections ko LLM ko bhejne se pehle upscale karta hai,
  taaki description zyada accurate bane.
- Pehli baar jo bhi model size chunenge wo auto-download hoga (yolov8s ~22MB, yolov8m ~52MB, yolov8l ~87MB).

## 🆕 Terminal Version (detect.py) — no UI, no Ollama, model benchmark

Agar aapko browser UI aur AI descriptions nahi chahiye — `detect.py` use karein.
Ye same YOLOv8 detection approach reuse karta hai jo `app.py` me hai, bas
Streamlit/Ollama hata diye gaye hain. Ab ye **sabhi 80 COCO objects** detect
karta hai (sirf person/dog tak limited nahi), aur default run par khud
**3 models benchmark** karke sabse fast model chunta hai.

### Kya naya hai

- **Confidence threshold default = 0.80** (sirf ≥0.80 confidence wale detections count hote hain)
- **Sirf person/dog nahi — jo bhi COCO object model ko dikhega wo detect/count hoga** (car, bicycle, cat, chair, laptop, etc.) — jinke zero detections hain unko print nahi karta
- **Default run par 3 models benchmark hote hain**: `yolov8n`, `yolov8s`, `yolov8m` — sabko exact same 2-second-sampled frames diye jaate hain (fair comparison), processing time measure hota hai (model download/load time exclude hai), aur automatically **fastest model** select hoke uske detailed results dikhte hain

### Usage

1. Videos `videos/` folder me daal dein.
2. Default (benchmark mode — n/s/m compare karke fastest use karega):
   ```bash
   python detect.py
   ```
3. Single-model mode (benchmark skip, seedha ek model use karo):
   ```bash
   python detect.py --model yolov8s.pt
   ```
4. Other options:
   ```bash
   python detect.py --interval 3     # frame interval seconds (default: 2)
   python detect.py --conf 0.80      # confidence threshold (default: 0.80)
   python detect.py --iou 0.45       # NMS IOU threshold (default: 0.45)
   ```

### Output example

```
Found 2 video(s).

============================================================
YOLO MODEL BENCHMARK
============================================================

Confidence Threshold : 0.8
Videos               : 2

------------------------------------------------------------
MODEL PERFORMANCE
------------------------------------------------------------

Model       Processing Time
--------------------------------
YOLOV8N     18.42 sec
YOLOV8S     31.76 sec
YOLOV8M     58.21 sec

============================================================
FASTEST MODEL: YOLOV8N
Processing Time: 18.42 sec
============================================================

============================================================
FINAL RESULTS
MODEL: YOLOV8N
CONFIDENCE: 0.8
INTERVAL: 2.0 seconds
============================================================

VIDEO: street.mp4

[00:00]
  car: 2
  dog: 1
  person: 3

[00:02]
  bicycle: 2
  car: 3
  dog: 1
  person: 4

------------------------------------------------------------

VIDEO: park.mp4

[00:00]
  dog: 2
  person: 5

============================================================
ALL VIDEOS PROCESSED
============================================================
```

Model ek hi baar (per benchmark run per model) load hota hai, phir saare
videos/frames ke liye reuse hota hai. Sabhi 3 models ko exact same
pre-extracted frames diye jaate hain, isliye comparison fair rehta hai.
Har frame me objects independently count hote hain, koi tracking/de-duplication nahi hai.

## Setup

### 1. Python dependencies install karein

```bash
pip install -r requirements.txt
```

### 2. Ollama install karein (local LLM runtime)

- https://ollama.com se download/install karein
- Fir vision model pull karein (koi ek chunein):

```bash
ollama pull llava        # accurate, thoda heavy
# ya
ollama pull moondream     # halka aur fast, kam RAM me chal jata hai
```

- Ollama background me chalta rehna chahiye (default: `http://localhost:11434`)

### 3. App run karein

```bash
streamlit run app.py
```

Browser me automatically khul jayega (usually `http://localhost:8501`)

## Notes / Limitations (MVP version)

- Ye tool sirf **"person present hai aur kaisa dikhta hai"** batata hai —
  ye **face recognition ya identity match nahi karta** (jaise abhi aapne bola tha).
- Same person agar multiple frames me dikhta hai to alag-alag detection ke roop me
  count hoga (no tracking/de-duplication abhi).
- Pehli baar YOLOv8n model (~6MB) auto-download hoga.
- Agar Ollama chal nahi raha to description column me error dikhega, lekin detection
  (bounding box + timestamp) fir bhi kaam karega.

## Future improvements (agar chahiye ho)

- Person tracking taki same person baar-baar count na ho
- Face embedding se "same person dikha kitni baar" jaisa grouping
- CSV/JSON export button
- GPU support (CUDA) for faster processing on long videos
