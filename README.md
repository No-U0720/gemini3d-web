# Orbbec Gemini 336L Web 3D Measurement

無螢幕（Headless）網頁版 3D 空間量測系統，專為 **Raspberry Pi 5**（樹莓派 5）與 **macOS** 設計。  
透過瀏覽器（MJPEG 即時串流）即可遠端進行：

- **兩點 3D 空間測距**：滑鼠左鍵點選 `P1`、`P2`，結合 D2C 軟體對齊與鏡頭畸變校正計算真實長度（mm）與高度差 `dZ`。
- **圓形物體直徑偵測**：點選圓形物體自動擬合外徑與真實直徑（mm），並可與兩點量測結果同時保留顯示。
- **深度熱圖檢查**：支援 `RGB` / `深度熱圖` / `疊合` 三種顯示切換。
- **平面深度鎖定 & 標準物校正**：支援點選平面或手動輸入鎖定 `Z`（適合反光金屬或未開雷射環境），並支援已知尺寸一鍵倍率校正。
- **遠端截圖與錄影**：一鍵截圖（`.jpg`）與錄製含標記的影片（`.mp4`），可直接從網頁側邊欄下載。

---

## Raspberry Pi 5 安裝與無螢幕使用步驟

### 1. 硬體與供電注意（重要）
- 若需開啟 **IR 雷射投射器**（反光金屬／黑色素面準確測距必備），樹莓派 5 務必使用 **官方 27W (`5V / 5A`) USB-C PD 電源**，並將 Gemini 336L **直插樹莓派的藍色 USB 3.0 孔**（避免使用無外接供電的多埠 Hub）。
- 若僅使用一般 `5V / 3A` 電源，USB 總電流會被限流在 600 mA，開啟 IR 雷射時可能會斷線重開。

### 2. 安裝系統相依套件與 udev 權限（免 `sudo`）
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv libusb-1.0-0-dev

# 建立虛擬環境
python3 -m venv ~/orbbec_venv
source ~/orbbec_venv/bin/activate
pip install flask numpy opencv-python
```

請依 [OrbbecSDK_v2 / pyorbbecsdk](https://github.com/orbbec/pyorbbecsdk) 官方說明安裝 Linux ARM64（`aarch64`）版 `pyorbbecsdk`，並執行 SDK 的 udev 規則腳本：
```bash
sudo bash install_udev_rules.sh
sudo udevadm control --reload && sudo udevadm trigger
```

### 3. 啟動網頁伺服器
```bash
git clone https://github.com/No-U0720/gemini3d-web.git
cd gemini3d-web
python app.py
```

啟動後終端機會顯示區網網址（例如 `http://192.168.x.x:5000`），直接在 Mac 或手機瀏覽器（建議 Firefox / Chrome）打開即可操作。

### 常用啟動參數
| 參數 | 預設值 | 說明 |
|---|---|---|
| `--host` | `0.0.0.0` | 監聽網路介面 |
| `--port` | `5000` | HTTP 埠號 |
| `--width` / `--height` | `1280` / `800` | RGB 與 Depth 解析度 |
| `--fps` | `15` | 串流幀率（若供電與頻寬充足可設 `30`） |
| `--laser` | `False` | 啟動時開啟 IR 雷射投射器 |
| `--plane-z` | `None` | 啟動時預設鎖定平面深度 Z (mm) |
| `--scale` | `1.0` | 預設尺寸倍率校正係數 |
| `--demo` | `False` | 無相機離線展示測試模式 |

---

## macOS 本機測試
```bash
# 使用包含 pyorbbecsdk 與 flask 的環境（macOS 存取 USB 需 sudo）
sudo /opt/miniconda3/envs/orbbec_env/bin/python app.py

# 無相機測試網頁介面
python app.py --demo
```
開啟瀏覽器前往 `http://127.0.0.1:5000`。
