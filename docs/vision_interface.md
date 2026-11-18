# 视觉分类接口说明

提供方：苏博晨  
调用方：前端模块、讲解生成模块  
代码位置：`vision/predict.py`

## Python 调用

```python
from vision.predict import predict_image

result = predict_image(image)
```

## 输入

`image` 支持三种形式：

| 类型 | 说明 |
| --- | --- |
| `str` / `pathlib.Path` | 图片文件路径 |
| `bytes` | 前端上传图片的字节流 |
| `PIL.Image.Image` | 已读取的 PIL 图片对象 |

示例：

```python
# 图片路径
result = predict_image("path/to/image.jpg")

# 前端上传文件 bytes
result = predict_image(uploaded_file_bytes)

# PIL 图片对象
result = predict_image(pil_image)
```

## 输出

完整返回示例：

```json
{
  "category": "recyclable",
  "category_zh": "可回收物",
  "confidence": 0.9231,
  "top_k": [
    {
      "category": "recyclable",
      "category_zh": "可回收物",
      "confidence": 0.9231
    },
    {
      "category": "hazardous",
      "category_zh": "有害垃圾",
      "confidence": 0.0452
    }
  ],
  "model_version": "resnet18-v1"
}
```

前端和大模型模块最少依赖这两个字段即可：

```json
{
  "category": "recyclable",
  "confidence": 0.9231
}
```

如果页面需要展示中文类别，可以读取 `category_zh`。

## 类别代码

| `category` | 中文含义 |
| --- | --- |
| `recyclable` | 可回收物 |
| `hazardous` | 有害垃圾 |
| `kitchen` | 厨余垃圾 |
| `other` | 其他垃圾 |

## 错误处理

调用方需要捕获以下异常：

| 异常 | 说明 |
| --- | --- |
| `CheckpointError` | 模型权重不存在或 checkpoint 格式错误 |
| `ImageInputError` | 图片路径不存在、图片损坏、字节流为空或输入类型不支持 |

## 前端联调建议

Streamlit 上传组件可以这样接入：

```python
uploaded_file = st.file_uploader("上传垃圾图片", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    result = predict_image(uploaded_file.getvalue())
    st.write(result["category_zh"], result["confidence"])
```

Gradio 上传组件如果拿到的是临时路径，可以直接传路径：

```python
def classify(image_path):
    return predict_image(image_path)
```

## 注意

- 仓库不会上传 `vision/checkpoints/best_model.pt`，需要本地训练或单独传模型权重文件。
- 仓库不会上传 `vision/data/` 下的数据集图片。
- 联调前请确认本地已安装 `vision/requirements.txt` 中的依赖。
