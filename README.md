# GAM4CEE Conference Room

**实测光照 + 时间 → 房间 PIR 活动分布。** 已包含训练好的 GAM，无需重新训练，也不需要原项目数据。

输出是**小时尺度的 PIR 活动指数**及相对活动占比，用于网页热力图；不是人数、实时人员位置或有人概率。

## 直接运行

推荐 Python 3.13。克隆后执行：

```bash
git clone https://github.com/shureduan/GAM4CEE_conference_room.git
cd GAM4CEE_conference_room
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m room_gam.server
```

Windows 激活环境使用 `.venv\Scripts\Activate.ps1`。

- 示例网页：<http://127.0.0.1:8000/demo/>
- 接口文档：<http://127.0.0.1:8000/docs>
- 模型信息：<http://127.0.0.1:8000/metadata>

网页已接好 API，默认用一个固定的白天示例。点击 **Use current time** 使用当前时间；把真实光照读数接入表单或直接调用 API 即可。

## 网页调用：POST /predict

```json
{
  "timestamp": "2026-11-23T13:00:00-05:00",
  "grid": "cells",
  "light": {
    "kind": "sensors",
    "unit": "adc",
    "K01": 3450,
    "K02": 1800,
    "K04": 3600
  }
}
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @examples/request.json
```

传感器位置：K01=(6,3)，K02=(0,2)，K04=(7,0)。光照单位为 **0–4095 的原设备 ADC**，不能直接填 lux。三点输入沿用原来的抛物线插值，同一列光照一致，x≤3 的模型光照至少为 1500。

若已有逐网格光照，改用 `light: {"kind":"grid","unit":"adc","values":[...]}`，`values` 必须为 **3 行 × 11 列**、索引 `[y][x]`、从 y=0 开始。这个模式直接使用测量值，不强加走道下限。示例见 [grid_request.json](examples/grid_request.json)。

`timestamp` 可省略，服务器会取当前时间。填写时必须带 UTC 的 `Z` 或时区偏移，服务器统一转为 **America/New_York**，自动处理夏令时。模型支持 **06:00≤时间<21:00**，范围外返回 422。按该小时的中点预测，例如 13:05 和 13:55 都使用 13.5。优先输入该小时的平均光照；瞬时读数是近似输入。

| 输出字段 | 含义 |
|---|---|
| `grid.x`, `grid.y` | 网格坐标；默认 x=0.5…10.5、y=0.5,1.5,2.5 |
| `pir_index[y][x]` | 非负预测活动指数，适合跨时间比较 |
| `activity_share[y][x]` | 区域活动占比，总和为 1；不是有人概率 |
| `relative_intensity[y][x]` | 当前图归一化至 0–1，适合配色，不适合比较不同时间总活动量 |
| `uncertainty.sd/lower_1sd/upper_1sd` | 标准差及非负截断的 ±1 SD 包络，非校准置信区间 |
| `summary.chair_uniformity` | 10 个椅子网格的 Jain 均匀度 |

所有矩阵都是 `[y][x]`，网页绘制时 **y=0 在底部**。`grid:"dense"` 返回 31×111 节点，可用于三维曲面；此时活动占比按节点代表面积加权。API 返回真实尺度，**没有论文图的 +90 显示偏移**。

前端 `fetch` 示例在 [examples/frontend.js](examples/frontend.js)。默认允许本地前端 3000/5173 端口；其他域名启动前设置 `CORS_ORIGINS=https://your-frontend.example`。`HOST=0.0.0.0` 可用于容器或局域网服务，`PORT` 默认 8000。

## 不开服务器也能跑

```bash
python -m room_gam.cli examples/request.json --output prediction.json
```

```python
from room_gam import RoomGAM
result = RoomGAM().predict(
    light={"kind": "sensors", "unit": "adc", "K01": 3450, "K02": 1800, "K04": 3600},
    timestamp="2026-11-23T13:00:00-05:00",
)
print(result["pir_index"])
```

## 模型含义与验证

当前模型为 `2026-12-03-v5-gam-2`，在 185 个重建小时场上重新拟合。门口 PIR 先逐分钟乘 0.6，再乘时间权重：12:00–14:00、17:30–18:30 为 1，其余为 0.4（纽约时间，左闭右开）。因此两个窗口内总系数为 0.6，其余为 0.24；加权后才汇总到小时，已包含在导出的模型中，前端不要再次乘权重。

x≤3 的门口区域使用加权后的历史**同一钟点**重建先验，固定不随输入光照变化；其他区域使用 GAM。接口仍按小时预测，不会在 17:30 时立即切换幅度。四时段论文图是时段平均，本接口是单小时结果，因此不会逐点等于那张图。新版图片见 [figures/](figures/)。

网格内相关系数 r=0.297（95% CI 0.213–0.370），不确定性指标 U=1−r²=0.912。留出最后四天的 R²=0.066、RMSE=15.11；不含光照的对照模型 RMSE=14.57，仍然更好。因此适合研究演示，尚未验证为实际占用检测或调光因果模型。详见 [MODEL_CARD.md](MODEL_CARD.md)。

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

`room_gam/artifacts/` 包含权重、基函数参数、方差网格和模型元数据。`tools/export_bundle.py` 用于从原研究项目重新导出，不是运行前提。若需要安装为 Python 包，可运行 `pip install .`，再使用 `gam-serve` / `gam-predict`。
