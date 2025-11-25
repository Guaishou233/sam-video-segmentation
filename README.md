# SAM3视频实例分割系统

基于SAM3的视频实例分割Gradio应用，支持视频上传、对象管理、交互式修正和结果保存。

## 功能特性

1. **视频上传**: 支持上传MP4、AVI、MOV等视频格式
2. **对象管理**: 支持添加、删除、更新要分割的对象（支持多个对象）
3. **视频分割**: 使用SAM3对视频进行实例分割
4. **帧浏览**: 可以浏览视频的每一帧
5. **交互式修正**: 在帧上添加正/负点进行修正，模型会重新识别附近帧
6. **最终校验**: 完成所有修正后，对全部帧进行重新识别校验
7. **结果保存**: 所有结果保存在服务器，浏览器只展示分割结果

## 环境要求

- Python 3.12+
- PyTorch 2.7+
- CUDA 12.6+ (推荐)
- SAM3 conda虚拟环境

## 安装步骤

1. 确保已激活sam3 conda虚拟环境：
```bash
conda activate sam3
```

2. 安装依赖：
```bash
cd segmentation
pip install -r requirements.txt
```

3. 确保SAM3已正确安装（在Sam3目录下）：
```bash
cd ../Sam3
pip install -e .
```

## 使用方法

1. 启动应用：

**方式1: 使用启动脚本（推荐）**
```bash
cd segmentation

# 使用默认GPU（GPU 1，如果有多个GPU）
./run.sh

# 指定GPU
./run.sh 0    # 使用GPU 0
./run.sh 1    # 使用GPU 1
./run.sh 2    # 使用GPU 2
```

**方式2: 直接运行Python脚本**
```bash
cd segmentation

# 使用默认GPU
python app.py

# 指定GPU
python app.py --gpu 0        # 使用GPU 0
python app.py --gpu 1        # 使用GPU 1

# 指定GPU和端口
python app.py --gpu 1 --port 7860

# 查看所有选项
python app.py --help
```

2. 在浏览器中访问：
   - **本地访问**: `http://localhost:7860` (在服务器上直接访问)
   - **远程访问**: `http://<服务器IP>:7860` (从本地电脑访问)
   
   注意：如果无法从本地电脑访问，请检查：
   - 服务器防火墙是否开放7860端口
   - 服务器网络配置是否允许外部访问
   - 启动时会显示服务器IP地址，使用该IP访问

3. 使用流程：
   - **Tab 1**: 上传视频，添加要分割的对象
   - **Tab 2**: 开始分割视频
   - **Tab 3**: 浏览帧，对识别错误的地方添加点进行修正
   - **Tab 4**: 完成所有修正后，进行最终校验

## 结果保存

所有结果保存在 `segmentation/results/<session_id>/` 目录下：
- `masks/`: 每帧的mask文件
- `visualizations/`: 可视化结果
- `metadata.json`: 元数据信息

## 注意事项

1. 首次运行会下载SAM3模型，需要Hugging Face认证
2. 视频处理需要GPU支持，建议使用CUDA
3. 大视频文件处理可能需要较长时间
4. 所有结果保存在服务器本地，不会传输到浏览器

## 故障排除

1. **模型加载失败**: 确保已通过Hugging Face认证 (`hf auth login`)
2. **CUDA错误**: 检查CUDA版本和PyTorch版本是否匹配
3. **内存不足**: 尝试处理较小的视频或减少同时处理的对象数量

