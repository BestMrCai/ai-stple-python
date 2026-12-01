# 魔镜 AI 造型 · 脸型分析

上传一张正脸照片，输出一份可打印的脸型 / 色彩分析报告（HTML + PDF）。
纯 Docker 运行，本机不需要装 Python。

## 快速开始

```bash
cd D:\codex-project\ai-styple

# 方式 A：基础版（mock 模式，秒级构建，仅演示版式）
docker compose up -d --build
#   http://localhost:8000

# 方式 B：真实 MediaPipe（推荐，真正测量关键点）
docker compose --profile full up -d --build
#   http://localhost:8001
```

两种方式可以同时跑，互不冲突：`8000` 是 mock，`8001` 是真实模型。

## 两种检测模式

| 模式 | 依赖 | 镜像 | 端口 | 说明 |
|---|---|---|---|---|
| `mock` | 无 | `Dockerfile`（569MB） | 8000 | 按标准正脸比例生成锚点。**只用于跑通流程和演示版式，不代表真实测量。** |
| `full` | `mediapipe` | `Dockerfile.full`（约 2.1GB） | 8001 | 真实 FaceMesh 468 点关键点。 |
| `auto` | 有则用 | 取决于镜像 | - | 优先 MediaPipe；装不上才退回 mock，降级原因写进 `/health`。 |

`/health` 会明确报出实际用的是哪个检测器：

```json
{"status":"ok","mode":"full","detector":{"requested":"full","resolved":"full"},"max_upload_mb":12}
```

> `APP_MODE=full` 下如果 MediaPipe 加载失败，接口直接返回 **503**，
> **不会**静默降级成 mock。否则用户会以为拿到了真实测量，实际是演示数据。

## 为什么 `Dockerfile.full` 不能基于 `ai-styple:local` 叠加

`mediapipe==0.10.20` 硬性要求 `numpy<2` 和 `protobuf<5`。如果基于已装好
numpy 2.x 的基础镜像再 `pip install mediapipe`，pip 会把 numpy 降级，
破坏已编译好的二进制 ABI（opencv / Pillow 都可能崩）。

所以 `Dockerfile.full` 从**同一个** `python:3.11-slim` 重新安装整套依赖，
保证 numpy 只有一个版本。`requirements.txt` 已统一锁 `numpy==1.26.4`。

## 构建参数

`Dockerfile` 与 `Dockerfile.full` 支持同样的构建期参数，都不会写进最终镜像：

| 参数 | 作用 | 示例 |
|---|---|---|
| `HTTP_PROXY` / `HTTPS_PROXY` | apt 与 pip 走宿主机代理 | `http://host.docker.internal:7890` |
| `DEBIAN_MIRROR` | 替换 deb 源，加速中文字体下载 | `https://mirrors.aliyun.com` |
| `PIP_INDEX_URL` | pip 镜像源 | `https://pypi.tuna.tsinghua.edu.cn/simple` |
| `PIP_TRUSTED_HOST` | 配合上一条使用 | `pypi.tuna.tsinghua.edu.cn` |

用 compose 时写进 `.env`（参考 `.env.example`）：

```dotenv
BUILD_HTTP_PROXY=http://host.docker.internal:7890
BUILD_HTTPS_PROXY=http://host.docker.internal:7890
BUILD_DEBIAN_MIRROR=https://mirrors.aliyun.com
```

直接用 docker build：

```bash
docker build -f Dockerfile.full -t ai-styple:full \
  --build-arg HTTP_PROXY=http://host.docker.internal:7890 \
  --build-arg HTTPS_PROXY=http://host.docker.internal:7890 \
  --build-arg DEBIAN_MIRROR=https://mirrors.aliyun.com .
```

> `host.docker.internal` 是宿主机在容器内的地址。Clash 若开了「允许局域网连接」
> 才监听在 0.0.0.0，否则容器访问不到。
>
> 实测：容器内直连 PyPI 通常可用，**apt 直连 deb.debian.org 常失败**，
> 所以构建 full 镜像时建议至少带上 `DEBIAN_MIRROR`。

## 目录结构

```
app/
  main.py            FastAPI 入口：上传 / 预览 / PDF / JSON
  analysis.py        编排：检测 → 测量 → 分档 → 置信度 → 结论
  metrics.py         指标注册表 + 几何公式 + 分档阈值
  quality.py         照片可用性（清晰度 / 亮度 / 人脸占比 / 姿态）
  color.py           白平衡 → LAB 采样 → 冷暖 / 明度 / 饱和度 / 对比度
  overlay.py         关键点与测量线标注
  recommend.py       造型推荐（标签匹配）
  pdf.py             HTML 渲染 + fpdf2 出 PDF
  templates/         报告模板（A4 三页）
  static/            上传页
  landmarks/         关键点检测：mock / mediapipe
data/
  uploads/           原图（运行期生成）
  reports/           标注图、报告 JSON、PDF（运行期生成）
  styles/            造型素材库，运营可直接改
scripts/selftest.py  自检，见下
```

## 自检

不需要真实照片，验证测量一致性、分档自洽、颜色分档、HTML/PDF/标注渲染。

```bash
# 基础链路
docker run --rm ai-styple:local python -m scripts.selftest

# 真实模型（必须用 full 镜像）
docker run --rm ai-styple:full python -m scripts.selftest --model
```

预期输出：

```
自检通过：
  指标数 27，分组 8
  脸型 圆脸，肤色 接近中性，PDF 53549 字节
```

`--model` 额外验证：

```
检测器   : mediapipe
锚点数   : 45 / 语义点 45
近似锚点 : ['hairline', 'hair_sample', 'cheek_left', 'cheek_right']
发际线来源: pixel  lift=0.138
三庭     : 28 / 36 / 36
模型自检通过
```

自检覆盖的关键不变量：

- 同一张图在不同画布比例（4:3 / 3:4 / 1:1 / 10:7）下测量值不漂移
- 三庭比例之和 ≈ 100%
- 无测量值的指标不得给出判定
- 冷暖分档必须随色相变化
- 采样锚点不能落在背景上
- **眉间点必须高于鼻根、高于眼睑上缘**（防止误用 168 号鼻根点）
- **发际线必须高于额顶点，且落在解剖区间内**

## MediaPipe 的近似点（重要）

FaceMesh 只输出面部 468 点，**不含**发际线、颧骨、下颌角、头发区域。
`mediapipe_det.py` 的处理方式：

| 锚点 | 处理方式 | 下游影响 |
|---|---|---|
| `hairline` | 沿额顶点→眉间中轴向上找"皮肤→头发"的亮度骤降；找不到则按额顶→下巴距离外推 `HAIRLINE_LIFT=0.115` | `upper_third`、`face_ratio` 置信度乘 0.45 / 0.7 |
| `cheek_left/right` | 用脸缘最外点 234/454 近似颧宽 | 依赖脸宽的指标置信度整体下调 |
| `hair_sample` | 由发际线再往上推 4.5% 脸长 | 发色采样可能偏保守 |

检测器会把近似点写进 `meta["approx"]`，报告据此自动降置信度，
并在 `notes` 里给出说明。**不会把推测当成实测。**

### 三庭取点：眉间用 9 号点，不是 168

这是一个容易踩的坑：MediaPipe 的 **168 号点是鼻根（nasion），落在双眼连线上**，
不是眉间（glabella）。用 168 算三庭会把中庭算小、上庭算大。

```
168 号点 y≈0.380  ← 鼻根，双眼连线
9   号点 y≈0.304  ← 眉间，两眉之间、眉弓水平  ✅ 三庭用这个
```

修正前后对同一张真人照片的对比：

| | 上庭 | 中庭 | 下庭 |
|---|---|---|---|
| 修正前（168） | 36% | 28% | 37% |
| 修正后（9） | 28% | 36% | 35% |

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查，返回请求模式与**实际解析到的**检测器 |
| GET | `/` | 上传页 |
| POST | `/api/analyze` | 返回完整 JSON（含 `id` 与文件路径） |
| POST | `/analyze` | 直接返回 HTML 报告 |
| GET | `/report/{id}.pdf` | 下载 PDF |
| GET | `/api/report/{id}.json` | 取历史结果 |
| GET | `/file/{name}` | 取原图 / 标注图 |

```bash
curl -F "file=@face.jpg;type=image/jpeg" http://localhost:8001/api/analyze
```

## 新增一项指标

只改 `app/metrics.py`：

```python
C["my_metric"] = MetricSpec(
    id="my_metric", no="35", group="五官 / 自定义", name="我的指标",
    kind="numeric", unit="%",
    formula=lambda g: g.eye_w / g.face_w * 100,
    fmt="{:.1f}",
    bands=[Band("偏小", lt=10), Band("适中", lt=20), Band("偏大")],
    explain="一句话说明这个指标在描述什么。",
)
# 再加进 SPECS 列表
```

模板会自动多一行，不需要改 HTML。

## 换模型

只需改 `landmarks/` 下对应文件里的 `IDX` 映射。
测量层依赖的是语义锚点名（如 `brow_center`、`chin_bottom`），不是模型索引。

## 已知限制

- `mock` 模式的数值来自规则生成的锚点，**不能当作真实人脸测量结果**。
- MediaPipe 没有发际线点：手机前置摄像头 + 刘海时，像素法可能失败并退回
  经验外推，此时「上庭比例」只能看趋势，不要看具体数字。
- 没有做 3D 姿态校正，侧转超过约 5° 后比例类指标会持续偏大。
  代码用 `head_yaw` 阈值压低置信度，但没有做几何纠正。
  （已做的是**滚转校正**：按双眼连线把脸转正后再测量。）
- 白平衡只有灰世界一种策略，强单色光源下仍会偏移。
- PDF 走 fpdf2，版式比 HTML 简化；需要像素级排版请装 `weasyprint`
  （`pdf.py` 会自动优先使用）。
- 未做鉴权、限流、原图定期清理。上生产前必须补：
  明示同意、原图定时删除、访问控制。

## 合规

报告内置声明：基于单张照片的可见特征、不构成医学诊断、不代表统一审美标准。
颜值与年龄类结论属于敏感内容，上线前请按所在地区法规评估是否需要
默认关闭或改为区间表达。