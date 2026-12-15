# XPCS Mask Editor Plus

[中文说明](#中文说明) | [English](#english)

A lightweight, single-file, cross-platform (Windows / macOS / Linux) web-based GUI for manually creating and editing detector masks on X-ray scattering / XPCS data (`.spe`, `.fits`, `.npy`, etc.), powered only by Python's standard library (`http.server`) and `numpy` + `matplotlib` (with optional `h5py`).

一个轻量级、单文件、跨平台（Windows / macOS / Linux）的网页端探测器 Mask 手动绘制工具。无需 Flask、FastAPI 或 Node.js，仅依赖 Python 标准库与 `numpy`、`matplotlib`（可选 `h5py`），即可在浏览器中交互式绘制、平移、缩放矩形/圆形/多边形 Mask，并一键导出 `.hdf`、`.npy` 和 `.jpg`。

---

## 中文说明

### 核心功能

- **零额外 Web 框架依赖**：单文件 `mask_editor_web_plus.py`，开箱即用，支持本地浏览器直接打开，也支持通过 SSH 端口转发在远程 Linux 服务器上运行。
- **多格式原生读取**：
  - 探测器图像：`.spe`（SPE 2.x / 3.0 内置纯 NumPy 解析）、`.fits` / `.fit` / `.fts`（内置纯 NumPy 解析，无需强制安装 `astropy`）、`.npy`、`.tif` / `.png` / `.jpg`。
  - 底图掩码（可选导入并叠加修改）：`.hdf` / `.h5`（读取 `M_ROIMask` 等数据集）、`.npy`。
- **矢量图形绘制与交互编辑（Plus 版特性）**：
  - **绘图工具**：矩形 `Rect (R)`、圆形 `Circle (C)`、多边形 `Poly (P)`。
  - **叠加与擦除**：支持 `+ Mask (遮挡)` 与 `- Erase (擦除)` 任意叠加组合。
  - **选中 / 平移 / 缩放 (`Select (V)`)**：
    - 画完图形可自动选中，直接拖动内部**平移**，拖动蓝白锚点**缩放半径 / 调整宽高 / 修改多边形顶点**。
    - 左侧面板支持**图层列表管理**及**精确数值输入**（圆心 `X/Y`、半径 `R`、矩形 `X0/Y0/Width/Height`）。
  - **完整撤销/重做**：支持 `Ctrl+Z` / `Ctrl+Y` 撤销与重做所有绘制、移动、缩放和删除操作。
- **科学图像显示控制**：实时切换 `ln(I + 1)` / 线性刻度、配色方案（`rainbow` / `inferno` / `viridis` / `gray`）、百分位对比度滑块、Mask 透明度，以及鼠标悬停 `(x, y, I)` 实时读数。
- **鲁棒三件套导出**：
  - `<prefix>.npy`：布尔数组（`True = 遮罩/坏点`，`False = 有效像素`）。
  - `<prefix>.jpg`：预览图（`origin="lower"`，遮罩区域涂灰，`ln(I + 1)` 彩虹色标）。
  - `<prefix>.hdf`：`M_ROIMask` (`uint8`，`1 = 遮罩`，`0 = 有效`)，可选 `Transpose HDF`；若环境未安装 `h5py`，会自动跳过 `.hdf` 并正常导出 `.npy` 和 `.jpg`。

### 零基础环境搭建（无需 VS Code）

仅需 **Python 3.8+** 以及 `numpy`、`matplotlib`（必装）和 `h5py`（需要导出 `.hdf` 时安装）。

#### 1. Windows
1. 前往 [python.org/downloads](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2Fdownloads%2F) 安装 Python 3（安装时**务必勾选 `Add python.exe to PATH`**）。
2. 打开存放脚本与数据的文件夹，在地址栏输入 `cmd` 回车，安装依赖（含国内清华镜像源以防超时）：
   ```bat
   python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy matplotlib h5py
   ```
3. 启动工具：
   ```bat
   python mask_editor_web_plus.py
   ```

#### 2. macOS
1. 前往 [python.org/downloads/macos](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2Fdownloads%2Fmacos%2F) 安装 Python 3（或使用 `brew install python`）。
2. 打开“终端”（Terminal），安装依赖：
   ```bash
   python3 -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy matplotlib h5py
   ```
3. 进入数据目录并启动（可在终端输入 `cd ` 后将文件夹拖入终端回车）：
   ```bash
   python3 mask_editor_web_plus.py
   ```

#### 3. Linux（桌面版 & 远程服务器）
1. 安装依赖（建议使用虚拟环境或 `conda`）：
   ```bash
   python3 -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy matplotlib h5py
   ```
2. **本机有桌面环境**：
   ```bash
   python3 mask_editor_web_plus.py
   ```
3. **无图形界面的远程服务器（SSH 端口转发）**：
   - 服务器端启动：
     ```bash
     python3 mask_editor_web_plus.py --no-browser --port 8765
     ```
   - 本地电脑终端建立隧道：
     ```bash
     ssh -L 8765:127.0.0.1:8765 user@your-server-ip
     ```
   - 本地浏览器访问 `http://127.0.0.1:8765`。

#### 一键自检
```bash
python -c "import numpy, matplotlib, h5py; print('OK')"
```

### 常用命令行参数与快捷键

**命令行参数**：
```bash
python mask_editor_web_plus.py [image_file] [--mask existing_mask.hdf] [--out-dir ./output] [--port 8765] [--no-browser]
```

**快捷键速查**：
| 快捷键 / 操作 | 功能 |
| :--- | :--- |
| `V` / `R` / `C` / `P` / `H` | 切换 选择 / 矩形 / 圆形 / 多边形 / 抓手平移 |
| `↑` `↓` `←` `→`（+ `Shift`） | 选中图形微调移动 `1 px`（`Shift` 为 `10 px`） |
| `+` / `-` 或 `[` / `]` | 缩放选中图形尺寸 |
| `Ctrl+Z` / `Ctrl+Y` | 撤销 / 重做 |
| `Ctrl+D` / `Delete` | 复制 / 删除选中图形 |
| 鼠标滚轮 / 右键拖拽 / `0` | 缩放画布 / 平移画布 / 适应窗口 |

---

## English

### Features

- **Zero Web Framework Dependencies**: Single-file `mask_editor_web_plus.py` using only Python stdlib (`http.server`), `numpy`, and `matplotlib` (optional `h5py` and `astropy`).
- **Native Detector Format Support**:
  - Images: `.spe` (SPE 2.x/3.0 via built-in pure-NumPy reader), `.fits` / `.fit` / `.fts` (built-in pure-NumPy reader, `astropy` optional), `.npy`, `.tif`, `.png`, `.jpg`.
  - Base Masks (optional): `.hdf` / `.h5` (`M_ROIMask`), `.npy`.
- **Interactive Vector Masking (Plus)**:
  - Draw stackable **Rectangles (`R`)**, **Circles (`C`)**, and **Polygons (`P`)** in `+ Mask` or `- Erase` mode.
  - **Select / Move / Resize (`V`)**: Drag inside any shape to translate it; drag control handles to resize circle radii, rectangle edges/corners, or polygon vertices; or edit exact numbers in the sidebar.
  - **Layer List & Full Undo/Redo**: Manage individual shapes in the sidebar and undo/redo (`Ctrl+Z` / `Ctrl+Y`) across draw, move, resize, and delete actions.
- **Display & Inspection**: Live `ln(I + 1)` / linear toggle, colormaps (`rainbow`, `inferno`, `viridis`, `gray`), percentile contrast sliders, mask opacity, wheel zoom, and live `(x, y, I)` readout.
- **Fault-Tolerant Export**:
  - `<prefix>.npy` (`bool`, `True = masked/bad`)
  - `<prefix>.jpg` (`origin="lower"`, masked pixels painted gray)
  - `<prefix>.hdf` (`M_ROIMask` `uint8`, `1 = masked/bad`, optional transpose; gracefully skipped if `h5py` is not installed).

### Quick Setup (No IDE Required)

Requires **Python 3.8+**, `numpy`, `matplotlib`, and optionally `h5py` (for `.hdf` export).

#### Windows
1. Install Python 3 from [python.org/downloads](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2Fdownloads%2F) (make sure to check **`Add python.exe to PATH`**).
2. Open Command Prompt (`cmd`) in your data folder and install dependencies:
   ```bat
   python -m pip install numpy matplotlib h5py
   ```
3. Run:
   ```bat
   python mask_editor_web_plus.py
   ```

#### macOS
1. Install Python 3 from [python.org/downloads/macos](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2Fdownloads%2Fmacos%2F) or `brew install python`.
2. Open Terminal and install dependencies:
   ```bash
   python3 -m pip install numpy matplotlib h5py
   ```
3. `cd` into your data folder and run:
   ```bash
   python3 mask_editor_web_plus.py
   ```

#### Linux (Local Desktop & Remote Server)
1. Install dependencies (inside `conda` or a virtual environment if preferred):
   ```bash
   python3 -m pip install numpy matplotlib h5py
   ```
2. **Local desktop**:
   ```bash
   python3 mask_editor_web_plus.py
   ```
3. **Remote server via SSH port forwarding**:
   ```bash
   # On remote server:
   python3 mask_editor_web_plus.py --no-browser --port 8765

   # On your local machine:
   ssh -L 8765:127.0.0.1:8765 user@your-server-ip
   ```
   Then open `http://127.0.0.1:8765` in your local browser.

### CLI Options & Shortcuts

```bash
python mask_editor_web_plus.py [image_file] [--mask existing_mask.hdf] [--out-dir ./output] [--port 8765] [--no-browser]
```

| Shortcut / Action | Description |
| :--- | :--- |
| `V` / `R` / `C` / `P` / `H` | Select / Rectangle / Circle / Polygon / Pan tool |
| `Arrow Keys` (`+ Shift`) | Nudge selected shape by `1 px` (`10 px` with `Shift`) |
| `+` / `-` or `[` / `]` | Scale selected shape |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+D` / `Delete` | Duplicate / Delete selected shape |
| Mouse Wheel / Right-Drag / `0` | Zoom / Pan canvas / Fit view |
