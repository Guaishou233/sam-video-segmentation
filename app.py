#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM3视频实例分割Gradio应用
支持视频上传、对象管理、交互式修正和结果保存
"""

import os
import json
import cv2
import numpy as np
import torch
import gradio as gr
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image
import tempfile
import shutil
from datetime import datetime
import argparse
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import io

# 配置matplotlib使用默认字体（避免中文字体警告）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# SAM3 imports
import sys
# 添加Sam3目录到Python路径
sam3_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Sam3'))
if sam3_path not in sys.path:
    sys.path.insert(0, sam3_path)

# 导入SAM3模块（linter可能无法识别动态路径，但运行时是正确的）
try:
    from sam3.model_builder import build_sam3_video_predictor  # type: ignore
    from sam3.visualization_utils import (  # type: ignore
        load_frame,
        prepare_masks_for_visualization,
        visualize_formatted_frame_output,
    )
except ImportError as e:
    raise ImportError(
        f"无法导入SAM3模块。请确保Sam3目录在正确的位置: {sam3_path}\n"
        f"错误详情: {e}"
    )

# 全局变量
predictor = None
current_session_id = None
current_video_path = None
current_video_frames = []
current_objects = {}  # {obj_id: {"text": str, "color": tuple}}
next_obj_id = 1
results_dir = Path(__file__).parent / "results"
results_dir.mkdir(exist_ok=True)

# 创建临时目录用于Gradio文件上传
temp_upload_dir = Path(__file__).parent / "temp_uploads"
temp_upload_dir.mkdir(exist_ok=True, mode=0o755)


def init_model(gpu_id=None):
    """初始化SAM3模型
    
    Args:
        gpu_id: 要使用的GPU ID（整数或整数列表）。如果为None，则使用默认值（GPU 1）
    """
    global predictor
    if predictor is None:
        print("正在初始化SAM3模型...")
        # 使用本地模型路径
        model_dir = Path(__file__).parent.parent / "Sam3" / "model"
        checkpoint_path = model_dir / "sam3.pt"
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"找不到模型文件: {checkpoint_path}\n"
                f"请确保模型文件存在于: {model_dir}"
            )
        
        print(f"使用本地模型: {checkpoint_path}")
        
        # 确定要使用的GPU
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            print(f"检测到 {num_gpus} 个GPU")
            
            if gpu_id is not None:
                # 用户指定了GPU
                if isinstance(gpu_id, int):
                    gpus_to_use = [gpu_id]
                elif isinstance(gpu_id, (list, tuple)):
                    gpus_to_use = list(gpu_id)
                else:
                    raise ValueError(f"无效的GPU ID: {gpu_id}")
                
                # 验证GPU ID是否有效
                for gpu in gpus_to_use:
                    if gpu < 0 or gpu >= num_gpus:
                        raise ValueError(f"GPU {gpu} 不存在。可用GPU: 0-{num_gpus-1}")
                
                print(f"使用指定的GPU: {gpus_to_use}")
            else:
                # 使用默认值：如果有多个GPU，使用GPU 1；否则使用GPU 0
                if num_gpus > 1:
                    gpus_to_use = [1]
                    print(f"使用默认GPU: {gpus_to_use}")
                else:
                    gpus_to_use = [0]
                    print(f"只有1个GPU，使用GPU: {gpus_to_use}")
        else:
            gpus_to_use = []
            print("警告: 未检测到CUDA，将使用CPU")
        
        # build_sam3_video_predictor 会将 checkpoint_path 传递给 Sam3VideoPredictor
        # Sam3VideoPredictor 会将其传递给 build_sam3_video_model
        # 注意：Sam3VideoPredictor.__init__ 不直接接受 load_from_HF 参数
        # 但如果我们提供了 checkpoint_path，build_sam3_video_model 会使用它
        predictor = build_sam3_video_predictor(
            checkpoint_path=str(checkpoint_path),
            gpus_to_use=gpus_to_use
        )
        print("SAM3模型初始化完成")
    return predictor


def abs_to_rel_coords(coords, img_width, img_height, coord_type="point"):
    """将绝对坐标转换为相对坐标（0-1范围）"""
    if coord_type == "point":
        return [[x / img_width, y / img_height] for x, y in coords]
    elif coord_type == "box":
        return [
            [x / img_width, y / img_height, w / img_width, h / img_height]
            for x, y, w, h in coords
        ]
    else:
        raise ValueError(f"Unknown coord_type: {coord_type}")


def load_video_frames(video_path):
    """加载视频帧"""
    if isinstance(video_path, str) and video_path.endswith((".mp4", ".avi", ".mov")):
        cap = cv2.VideoCapture(video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames
    else:
        # 假设是JPEG文件夹
        import glob
        frame_paths = glob.glob(os.path.join(video_path, "*.jpg"))
        try:
            frame_paths.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        except ValueError:
            frame_paths.sort()
        frames = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in frame_paths]
        return frames


def save_results(session_id, outputs_per_frame, video_frames):
    """保存分割结果到服务器"""
    session_dir = results_dir / session_id
    session_dir.mkdir(exist_ok=True)
    
    # 保存分割结果（masks）
    masks_dir = session_dir / "masks"
    masks_dir.mkdir(exist_ok=True)
    
    # 保存可视化结果
    vis_dir = session_dir / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    
    # 保存元数据
    metadata = {
        "session_id": session_id,
        "num_frames": len(video_frames),
        "objects": current_objects,
        "timestamp": datetime.now().isoformat(),
    }
    
    with open(session_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
        # 保存每一帧的mask
        for frame_idx, output in outputs_per_frame.items():
            # SAM3的输出格式可能是多种形式，需要适配
            masks = None
            obj_ids = None
            
            # 尝试不同的输出格式
            if isinstance(output, dict):
                # 格式1: {obj_id: mask}
                if all(isinstance(k, (int, np.integer)) for k in output.keys()):
                    obj_ids = list(output.keys())
                    masks = list(output.values())
                # 格式2: {"out_binary_masks": ..., "out_obj_ids": ...}
                elif "out_binary_masks" in output and "out_obj_ids" in output:
                    masks = output["out_binary_masks"]
                    obj_ids = output["out_obj_ids"]
                    if torch.is_tensor(masks):
                        masks = masks.cpu().numpy()
                    if torch.is_tensor(obj_ids):
                        obj_ids = obj_ids.cpu().numpy().tolist()
                    elif isinstance(obj_ids, np.ndarray):
                        obj_ids = obj_ids.tolist()
                # 格式3: {"masks": ..., "obj_ids": ...}
                elif "masks" in output:
                    masks = output["masks"]
                    obj_ids = output.get("obj_ids", [])
                    if isinstance(masks, dict):
                        obj_ids = list(masks.keys())
                        masks = list(masks.values())
            
            if masks is None or len(masks) == 0:
                continue
            
            # 保存mask数据
            frame_mask_data = {
                "frame_idx": int(frame_idx),
                "masks": [],
            }
            
            for i, mask in enumerate(masks):
                # 确保obj_ids是列表而不是numpy数组，避免布尔判断错误
                if obj_ids is not None and len(obj_ids) > 0 and i < len(obj_ids):
                    obj_id = obj_ids[i]
                    # 如果obj_id是numpy标量，转换为Python int
                    if isinstance(obj_id, (np.integer, np.ndarray)):
                        obj_id = int(obj_id)
                else:
                    obj_id = i
                # 确保mask是numpy数组
                if torch.is_tensor(mask):
                    mask = mask.cpu().numpy()
                # 确保mask是2D
                if mask.ndim > 2:
                    mask = mask.squeeze()
                mask_binary = (mask > 0.5).astype(np.uint8) * 255
                mask_path = masks_dir / f"frame_{frame_idx:05d}_obj_{obj_id}.png"
                cv2.imwrite(str(mask_path), mask_binary)
                
                frame_mask_data["masks"].append({
                    "obj_id": int(obj_id),
                    "mask_path": str(mask_path.relative_to(session_dir)),
                })
            
            # 保存帧的mask元数据
            with open(masks_dir / f"frame_{frame_idx:05d}_metadata.json", "w") as f:
                json.dump(frame_mask_data, f, indent=2)
    
    return str(session_dir)


def upload_video(video_file):
    """处理视频上传"""
    global current_session_id, current_video_path, current_video_frames, current_objects, next_obj_id
    
    if video_file is None:
        return None, "请上传视频文件", None, "", gr.update(maximum=0)
    
    try:
        # Gradio上传的文件路径可能是临时路径，需要复制到我们的目录
        # video_file.name 是Gradio提供的临时文件路径
        if not os.path.exists(video_file.name):
            return None, f"无法找到上传的文件: {video_file.name}", None, "", gr.update(maximum=0)
        
        # 保存上传的视频到项目临时目录（避免权限问题）
        temp_dir = temp_upload_dir / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        temp_dir.mkdir(exist_ok=True, mode=0o755)
        video_filename = os.path.basename(video_file.name) or "uploaded_video.mp4"
        video_path = temp_dir / video_filename
        shutil.copy(video_file.name, str(video_path))
        video_path = str(video_path)
        
        # 加载视频帧
        current_video_frames = load_video_frames(video_path)
        if len(current_video_frames) == 0:
            return None, "无法加载视频帧", None, "", gr.update(maximum=0)
        
        # 初始化模型
        predictor = init_model()
        
        # 创建会话
        response = predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=video_path,
            )
        )
        current_session_id = response["session_id"]
        current_video_path = video_path
        
        # 重置对象列表
        current_objects = {}
        next_obj_id = 1
        
        # 显示第一帧
        first_frame = Image.fromarray(current_video_frames[0])
        max_frame = max(0, len(current_video_frames) - 1)
        
        # 返回结果（包括滑块更新）
        return (
            first_frame,
            f"视频上传成功！共 {len(current_video_frames)} 帧（最大索引: {max_frame}）。请切换到Tab 3浏览帧。",
            first_frame,
            f"当前帧: 0 / {max_frame}",
            gr.update(maximum=max_frame, value=0)  # 更新滑块最大值
        )
    except Exception as e:
        import traceback
        error_msg = f"上传视频时出错: {str(e)}\n{traceback.format_exc()}"
        return None, error_msg, None, "", gr.update(maximum=0)


def add_object(text_prompt):
    """添加要分割的对象"""
    global current_objects, next_obj_id
    
    if not text_prompt or not text_prompt.strip():
        return "请输入对象描述", get_objects_list()
    
    if current_session_id is None:
        return "请先上传视频", get_objects_list()
    
    obj_id = next_obj_id
    current_objects[obj_id] = {
        "text": text_prompt.strip(),
        "color": tuple(np.random.randint(0, 255, 3).tolist()),
    }
    next_obj_id += 1
    
    return f"对象 '{text_prompt}' 已添加 (ID: {obj_id})", get_objects_list()


def delete_object(obj_id_str):
    """删除对象"""
    global current_objects
    
    if not obj_id_str:
        return "请选择要删除的对象", get_objects_list()
    
    try:
        obj_id = int(obj_id_str)
        if obj_id in current_objects:
            del current_objects[obj_id]
            return f"对象 {obj_id} 已删除", get_objects_list()
        else:
            return f"对象 {obj_id} 不存在", get_objects_list()
    except ValueError:
        return "无效的对象ID", get_objects_list()


def update_object(obj_id_str, new_text):
    """更新对象描述"""
    global current_objects
    
    if not obj_id_str or not new_text:
        return "请选择对象并输入新描述", get_objects_list()
    
    try:
        obj_id = int(obj_id_str)
        if obj_id in current_objects:
            current_objects[obj_id]["text"] = new_text.strip()
            return f"对象 {obj_id} 已更新", get_objects_list()
        else:
            return f"对象 {obj_id} 不存在", get_objects_list()
    except ValueError:
        return "无效的对象ID", get_objects_list()


def get_objects_list():
    """获取对象列表的HTML显示"""
    if not current_objects:
        return "<h4>对象列表</h4><p>暂无对象</p>"
    
    html = "<h4>对象列表</h4>"
    html += "<table style='width:100%; border-collapse: collapse;'>"
    html += "<tr><th style='border:1px solid #ddd; padding:8px;'>ID</th><th style='border:1px solid #ddd; padding:8px;'>描述</th></tr>"
    for obj_id, obj_info in current_objects.items():
        html += f"<tr><td style='border:1px solid #ddd; padding:8px;'>{obj_id}</td><td style='border:1px solid #ddd; padding:8px;'>{obj_info['text']}</td></tr>"
    html += "</table>"
    return html


def segment_video(progress=gr.Progress()):
    """对视频进行分割"""
    global current_session_id, current_objects
    
    if current_session_id is None:
        return None, "请先上传视频", None
    
    if not current_objects:
        return None, "请先添加要分割的对象", None
    
    try:
        progress(0, desc="初始化模型...")
        predictor = init_model()
        
        progress(0.1, desc="重置会话...")
        # 重置会话
        predictor.handle_request(
            request=dict(
                type="reset_session",
                session_id=current_session_id,
            )
        )
        
        progress(0.2, desc="添加文本提示...")
        # 为每个对象添加文本提示
        for idx, (obj_id, obj_info) in enumerate(current_objects.items()):
            print(f"[进度] 添加对象 {obj_id}: {obj_info['text']}")
            response = predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=current_session_id,
                    frame_index=0,
                    text=obj_info["text"],
                )
            )
            progress(0.2 + (idx + 1) / len(current_objects) * 0.1, desc=f"添加对象 {obj_id}...")
        
        progress(0.3, desc="开始传播到整个视频...")
        # 传播到整个视频
        total_frames = len(current_video_frames)
        outputs_per_frame = {}
        processed_frames = 0
        
        print(f"[进度] 开始传播，共 {total_frames} 帧")
        for response in predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=current_session_id,
            )
        ):
            frame_idx = response["frame_index"]
            outputs_per_frame[frame_idx] = response["outputs"]
            processed_frames += 1
            
            # 更新进度（30% - 80%）
            progress_value = 0.3 + (processed_frames / total_frames) * 0.5
            progress(progress_value, desc=f"处理帧 {processed_frames}/{total_frames}...")
            
            if processed_frames % 10 == 0:
                print(f"[进度] 已处理 {processed_frames}/{total_frames} 帧 ({processed_frames*100//total_frames}%)")
        
        print(f"[进度] 传播完成，共处理 {len(outputs_per_frame)} 帧")
        
        progress(0.8, desc="保存结果...")
        # 保存结果
        session_dir = save_results(current_session_id, outputs_per_frame, current_video_frames)
        print(f"[进度] 结果已保存到: {session_dir}")
        
        progress(0.9, desc="生成可视化...")
        # 准备可视化
        outputs_vis = prepare_masks_for_visualization(outputs_per_frame)
        
        # 显示第一帧的结果
        first_frame_vis = visualize_frame_with_masks(0, outputs_vis)
        
        progress(1.0, desc="完成！")
        return (
            first_frame_vis,
            f"分割完成！结果已保存到: {session_dir}",
            first_frame_vis
        )
    except Exception as e:
        import traceback
        error_msg = f"分割视频时出错: {str(e)}\n{traceback.format_exc()}"
        print(f"[错误] {error_msg}")
        return None, error_msg, None


def visualize_frame_with_masks(frame_idx, outputs_vis):
    """可视化带mask的帧（只使用mask，不使用bbox）"""
    try:
        if frame_idx >= len(current_video_frames):
            return None
        
        frame = current_video_frames[frame_idx]
        
        # 如果有输出，只使用mask进行可视化（不使用bbox）
        if frame_idx in outputs_vis and outputs_vis:
            output = outputs_vis.get(frame_idx, {})
            
            # 处理不同的输出格式
            masks_dict = {}
            if isinstance(output, dict):
                # 格式1: {obj_id: mask} - 直接使用
                if all(isinstance(k, (int, np.integer)) for k in output.keys()):
                    masks_dict = output
                # 格式2: {"masks": ..., "obj_ids": ...}
                elif "masks" in output:
                    masks = output["masks"]
                    obj_ids = output.get("obj_ids", [])
                    if not obj_ids and isinstance(masks, dict):
                        masks_dict = masks
                    elif obj_ids and isinstance(masks, (list, tuple)):
                        masks_dict = {obj_ids[i]: masks[i] for i in range(min(len(obj_ids), len(masks)))}
                # 格式3: {"out_binary_masks": ..., "out_obj_ids": ...}
                elif "out_binary_masks" in output and "out_obj_ids" in output:
                    masks = output["out_binary_masks"]
                    obj_ids = output["out_obj_ids"]
                    if isinstance(obj_ids, (list, tuple, np.ndarray)):
                        obj_ids_list = obj_ids.tolist() if isinstance(obj_ids, np.ndarray) else list(obj_ids)
                        if isinstance(masks, (list, tuple, np.ndarray)):
                            masks_list = list(masks) if not isinstance(masks, np.ndarray) else masks.tolist()
                            masks_dict = {int(obj_ids_list[i]): masks_list[i] for i in range(min(len(obj_ids_list), len(masks_list)))}
            
            # 只使用mask进行可视化，不绘制bbox
            if masks_dict:
                overlay = frame.copy().astype(np.float32)
                for obj_id, mask in masks_dict.items():
                    # 确保mask是numpy数组
                    if torch.is_tensor(mask):
                        mask = mask.cpu().numpy()
                    elif isinstance(mask, list):
                        mask = np.array(mask)
                    
                    # 确保mask是2D
                    if mask.ndim > 2:
                        mask = mask.squeeze()
                    
                    # 获取对象颜色
                    if obj_id in current_objects:
                        color = np.array(current_objects[obj_id]["color"])
                    else:
                        # 如果没有定义颜色，使用默认颜色
                        color = np.array([255, 0, 0])  # 红色
                    
                    # 创建mask布尔数组
                    mask_bool = mask > 0.5
                    
                    # 只在mask区域叠加颜色（不绘制bbox）
                    overlay[mask_bool] = overlay[mask_bool] * 0.6 + color * 0.4
                
                return Image.fromarray(overlay.astype(np.uint8))
        
        # 没有mask，直接返回原帧
        return Image.fromarray(frame)
    except Exception as e:
        import traceback
        print(f"可视化帧时出错: {e}\n{traceback.format_exc()}")
        if frame_idx < len(current_video_frames):
            return Image.fromarray(current_video_frames[frame_idx])
        return None


def browse_frame(frame_slider):
    """浏览指定帧"""
    global current_video_frames
    
    if not current_video_frames:
        return None, "请先上传视频", gr.update(maximum=0), gr.update(maximum=0)
    
    try:
        frame_idx = int(float(frame_slider))  # 处理可能的浮点数
    except (ValueError, TypeError):
        frame_idx = 0
    
    max_frame = max(0, len(current_video_frames) - 1)
    
    # 确保frame_idx在有效范围内
    if frame_idx < 0:
        frame_idx = 0
    elif frame_idx >= len(current_video_frames):
        frame_idx = max_frame
    
    # 获取当前帧
    if frame_idx < len(current_video_frames):
        frame = Image.fromarray(current_video_frames[frame_idx])
    else:
        frame = Image.fromarray(current_video_frames[0])
        frame_idx = 0
    
    # 尝试加载该帧的分割结果
    frame_with_masks = None
    session_dir = results_dir / current_session_id if current_session_id else None
    if session_dir and session_dir.exists():
        # 尝试从保存的结果中加载
        masks_dir = session_dir / "masks"
        if masks_dir.exists():
            # 加载该帧的mask元数据
            mask_meta_path = masks_dir / f"frame_{frame_idx:05d}_metadata.json"
            if mask_meta_path.exists():
                try:
                    with open(mask_meta_path, "r") as f:
                        mask_data = json.load(f)
                    
                    # 构建outputs格式用于可视化
                    outputs_vis = {}
                    frame_output = {}
                    for mask_info in mask_data["masks"]:
                        obj_id = mask_info["obj_id"]
                        mask_path = session_dir / mask_info["mask_path"]
                        if mask_path.exists():
                            mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                            mask_bool = (mask_img > 127).astype(np.float32)
                            frame_output[obj_id] = mask_bool
                    
                    if frame_output:
                        outputs_vis[frame_idx] = frame_output
                        frame_with_masks = visualize_frame_with_masks(frame_idx, outputs_vis)
                except Exception as e:
                    print(f"加载mask时出错: {e}")
    
    if frame_with_masks is None:
        frame_with_masks = frame
    
    # 返回帧显示、状态信息和滑块更新
    return frame_with_masks, f"当前帧: {frame_idx} / {max_frame}", gr.update(maximum=max_frame, value=frame_idx)


def add_point_correction(frame_idx, points_input, is_positive, frame_range, progress=gr.Progress()):
    """在帧上添加点进行修正（支持多个对象，每个对象有独立的坐标点）
    
    Args:
        frame_idx: 当前帧索引
        points_input: 点输入字符串，格式：对象ID1,x1,y1;对象ID2,x2,y2;... 或 对象ID,x,y（单个点）
        is_positive: 是否为正点
        frame_range: 要处理的帧范围（当前帧前后各多少帧）
    """
    global current_session_id
    
    if current_session_id is None:
        return None, "请先上传视频并完成初始分割"
    
    if not points_input or not points_input.strip():
        return None, "请输入点信息（格式：对象ID,x,y 或多个点用分号分隔：对象ID1,x1,y1;对象ID2,x2,y2）"
    
    try:
        progress(0, desc="开始处理...")
        
        frame_idx = int(frame_idx)
        frame_range = int(frame_range) if frame_range else 5  # 默认前后5帧
        
        # 解析点输入：格式为 "对象ID,x,y" 或 "对象ID1,x1,y1;对象ID2,x2,y2;..."
        points_list = []
        point_strs = [s.strip() for s in points_input.split(';') if s.strip()]
        
        for point_str in point_strs:
            parts = [p.strip() for p in point_str.split(',') if p.strip()]
            if len(parts) != 3:
                return None, f"点格式错误: {point_str}。正确格式：对象ID,x,y"
            
            try:
                obj_id = int(parts[0])
                x = int(float(parts[1]))
                y = int(float(parts[2]))
                
                if obj_id not in current_objects:
                    return None, f"对象 {obj_id} 不存在"
                
                points_list.append((obj_id, x, y))
            except (ValueError, IndexError) as e:
                return None, f"点格式错误: {point_str}。正确格式：对象ID,x,y。错误: {str(e)}"
        
        if not points_list:
            return None, "请至少输入一个有效的点"
        
        if frame_idx >= len(current_video_frames):
            return None, f"帧索引 {frame_idx} 超出范围"
        
        predictor = init_model()
        
        # 确保当前线程使用正确的GPU设备
        model_device = next(predictor.model.parameters()).device
        if torch.cuda.is_available() and 'cuda' in str(model_device):
            torch.cuda.set_device(model_device)
            print(f"[进度] 设置当前设备为: {model_device}")
        
        progress(0.1, desc="准备点坐标...")
        # 获取当前帧尺寸
        frame = current_video_frames[frame_idx]
        img_height, img_width = frame.shape[:2]
        
        # 获取模型所在的设备和数据类型
        model_dtype = next(predictor.model.parameters()).dtype
        
        progress(0.2, desc=f"添加点提示到 {len(points_list)} 个对象...")
        # 为每个对象添加独立的点提示
        for obj_id, x, y in points_list:
            # 确保坐标在范围内
            x = max(0, min(img_width - 1, int(x)))
            y = max(0, min(img_height - 1, int(y)))
            
            # 转换坐标
            points_abs = np.array([[x, y]])
            
            points_tensor = torch.tensor(
                abs_to_rel_coords(points_abs, img_width, img_height, coord_type="point"),
                dtype=model_dtype,
            )
            point_labels = torch.tensor([1 if is_positive else 0], dtype=torch.int32)
            
            # 确保张量在正确的设备上
            points_tensor = points_tensor.to(model_device)
            point_labels = point_labels.to(model_device)
            
            print(f"[进度] 添加{'正' if is_positive else '负'}点 ({x}, {y}) 到帧 {frame_idx}，对象 {obj_id}")
            response = predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=current_session_id,
                    frame_index=frame_idx,
                    points=points_tensor,
                    point_labels=point_labels,
                    obj_id=obj_id,
                )
            )
        
        # 计算要处理的帧范围
        start_frame = max(0, frame_idx - frame_range)
        end_frame = min(len(current_video_frames) - 1, frame_idx + frame_range)
        frames_to_process = list(range(start_frame, end_frame + 1))
        num_frames_to_process = len(frames_to_process)
        
        progress(0.3, desc=f"开始处理帧 {start_frame}-{end_frame}（共{num_frames_to_process}帧）...")
        print(f"[进度] 开始处理帧范围: {start_frame}-{end_frame}（共{num_frames_to_process}帧）")
        
        # 先加载已有的结果（不在处理范围内的帧）
        outputs_per_frame = {}
        session_dir = results_dir / current_session_id if current_session_id else None
        if session_dir and session_dir.exists():
            masks_dir = session_dir / "masks"
            if masks_dir.exists():
                # 加载已有帧的结果
                for existing_frame_idx in range(len(current_video_frames)):
                    if existing_frame_idx not in frames_to_process:
                        mask_meta_path = masks_dir / f"frame_{existing_frame_idx:05d}_metadata.json"
                        if mask_meta_path.exists():
                            try:
                                with open(mask_meta_path, "r") as f:
                                    mask_data = json.load(f)
                                frame_output = {}
                                for mask_info in mask_data["masks"]:
                                    obj_id = mask_info["obj_id"]
                                    mask_path = session_dir / mask_info["mask_path"]
                                    if mask_path.exists():
                                        mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                                        mask_bool = (mask_img > 127).astype(np.float32)
                                        frame_output[obj_id] = mask_bool
                                if frame_output:
                                    outputs_per_frame[existing_frame_idx] = frame_output
                            except Exception as e:
                                print(f"加载帧 {existing_frame_idx} 的结果时出错: {e}")
        
        # 处理指定范围的帧
        # 使用start_frame_index和max_frame_num_to_track参数来限制处理范围
        processed_frames = 0
        for response in predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=current_session_id,
                start_frame_index=start_frame,
                max_frame_num_to_track=num_frames_to_process,
            )
        ):
            frame_idx_resp = response["frame_index"]
            
            # 只保存指定范围内的帧
            if frame_idx_resp in frames_to_process:
                # 只保存mask，不保存bbox
                frame_outputs = response["outputs"]
                # 确保输出格式正确（只包含mask）
                # 处理不同的输出格式
                if isinstance(frame_outputs, dict):
                    if "out_binary_masks" in frame_outputs and "out_obj_ids" in frame_outputs:
                        # 格式: {"out_binary_masks": array, "out_obj_ids": array}
                        masks = frame_outputs["out_binary_masks"]
                        obj_ids = frame_outputs["out_obj_ids"]
                        # 转换为 {obj_id: mask} 格式
                        frame_output = {}
                        if isinstance(obj_ids, (list, np.ndarray)):
                            obj_ids_list = obj_ids.tolist() if hasattr(obj_ids, 'tolist') else list(obj_ids)
                            for i, obj_id in enumerate(obj_ids_list):
                                if i < len(masks):
                                    mask = masks[i]
                                    if hasattr(mask, 'any') and mask.any():  # 只保存非空mask
                                        frame_output[int(obj_id)] = mask
                        outputs_per_frame[frame_idx_resp] = frame_output
                    elif all(isinstance(k, (int, np.integer)) for k in frame_outputs.keys()):
                        # 格式: {obj_id: mask}，直接使用
                        outputs_per_frame[frame_idx_resp] = frame_outputs
                    else:
                        # 其他格式，尝试转换
                        frame_output = {}
                        for key, value in frame_outputs.items():
                            if isinstance(key, (int, np.integer)):
                                frame_output[int(key)] = value
                        if frame_output:
                            outputs_per_frame[frame_idx_resp] = frame_output
                        else:
                            outputs_per_frame[frame_idx_resp] = frame_outputs
                else:
                    outputs_per_frame[frame_idx_resp] = frame_outputs
                
                processed_frames += 1
                
                # 更新进度（30% - 85%）
                progress_value = 0.3 + (processed_frames / num_frames_to_process) * 0.55
                progress(progress_value, desc=f"处理帧 {processed_frames}/{num_frames_to_process}...")
                
                print(f"[进度] 已处理帧 {frame_idx_resp} ({processed_frames}/{num_frames_to_process})")
        
        print(f"[进度] 传播完成，共处理 {processed_frames} 帧")
        
        progress(0.85, desc="保存结果...")
        # 更新保存的结果（只更新处理过的帧）
        save_results(current_session_id, outputs_per_frame, current_video_frames)
        print("[进度] 结果已保存")
        
        progress(0.9, desc="生成可视化...")
        # 可视化当前帧
        # outputs_per_frame 已经是 {frame_idx: {obj_id: mask}} 格式，可以直接使用
        # 不需要调用 prepare_masks_for_visualization，因为它期望不同的格式
        frame_vis = visualize_frame_with_masks(frame_idx, outputs_per_frame)
        
        progress(1.0, desc="完成！")
        points_str_display = "; ".join([f"对象{obj_id}({x},{y})" for obj_id, x, y in points_list])
        return frame_vis, f"已添加{'正' if is_positive else '负'}点: {points_str_display}，已重新识别帧 {start_frame}-{end_frame}（共{len(frames_to_process)}帧）"
    except Exception as e:
        import traceback
        error_msg = f"添加点修正时出错: {str(e)}\n{traceback.format_exc()}"
        print(f"[错误] {error_msg}")
        return None, error_msg


def final_validation(progress=gr.Progress()):
    """最终校验所有帧"""
    global current_session_id
    
    if current_session_id is None:
        return None, "请先上传视频并完成初始分割"
    
    try:
        progress(0, desc="初始化模型...")
        predictor = init_model()
        
        progress(0.1, desc="开始最终校验...")
        # 重新传播整个视频
        total_frames = len(current_video_frames)
        outputs_per_frame = {}
        processed_frames = 0
        
        print(f"[进度] 开始最终校验，共 {total_frames} 帧")
        for response in predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=current_session_id,
            )
        ):
            frame_idx = response["frame_index"]
            outputs_per_frame[frame_idx] = response["outputs"]
            processed_frames += 1
            
            # 更新进度（10% - 80%）
            progress_value = 0.1 + (processed_frames / total_frames) * 0.7
            progress(progress_value, desc=f"校验帧 {processed_frames}/{total_frames}...")
            
            if processed_frames % 10 == 0:
                print(f"[进度] 已校验 {processed_frames}/{total_frames} 帧 ({processed_frames*100//total_frames}%)")
        
        print(f"[进度] 校验完成，共处理 {len(outputs_per_frame)} 帧")
        
        progress(0.8, desc="保存最终结果...")
        # 保存最终结果
        session_dir = save_results(current_session_id, outputs_per_frame, current_video_frames)
        print(f"[进度] 最终结果已保存到: {session_dir}")
        
        progress(0.9, desc="生成可视化...")
        # 准备可视化
        outputs_vis = prepare_masks_for_visualization(outputs_per_frame)
        
        # 显示第一帧的结果
        first_frame_vis = visualize_frame_with_masks(0, outputs_vis)
        
        progress(1.0, desc="完成！")
        return (
            first_frame_vis,
            f"最终校验完成！所有帧已重新识别。结果已保存到: {session_dir}"
        )
    except Exception as e:
        import traceback
        error_msg = f"最终校验时出错: {str(e)}\n{traceback.format_exc()}"
        print(f"[错误] {error_msg}")
        return None, error_msg


# 创建Gradio界面
def create_interface():
    with gr.Blocks(title="SAM3视频实例分割") as demo:
        gr.Markdown("# SAM3视频实例分割系统")
        gr.Markdown("上传视频，添加要分割的对象，进行分割和交互式修正")
        
        with gr.Tabs():
            # Tab 1: 视频上传和对象管理
            with gr.Tab("1. 视频上传和对象管理"):
                with gr.Row():
                    with gr.Column():
                        video_input = gr.File(label="上传视频", file_types=["video"])
                        upload_btn = gr.Button("上传视频", variant="primary")
                        upload_status = gr.Textbox(label="状态", interactive=False)
                    
                    with gr.Column():
                        video_preview = gr.Image(label="视频预览")
                        frame_info = gr.Textbox(label="帧信息", interactive=False)
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 对象管理")
                        object_text = gr.Textbox(label="对象描述", placeholder="例如: person, car, dog")
                        with gr.Row():
                            add_obj_btn = gr.Button("添加对象", variant="primary")
                            delete_obj_btn = gr.Button("删除对象")
                            update_obj_btn = gr.Button("更新对象")
                        obj_id_input = gr.Textbox(label="对象ID（用于删除/更新）", placeholder="输入对象ID")
                        new_text_input = gr.Textbox(label="新描述（用于更新）", placeholder="输入新描述")
                        object_status = gr.Textbox(label="操作状态", interactive=False)
                    
                    with gr.Column():
                        objects_display = gr.HTML(value="<h4>对象列表</h4><p>暂无对象</p>", elem_id="objects_display", label=None)
                
                # 注意：frame_slider在Tab 3中定义，这里先不更新它
                # 上传视频后，frame_slider会在Tab 3中自动更新
                upload_btn.click(
                    upload_video,
                    inputs=[video_input],
                    outputs=[video_preview, upload_status, video_preview, frame_info]
                )
                
                add_obj_btn.click(
                    add_object,
                    inputs=[object_text],
                    outputs=[object_status, objects_display]
                )
                
                delete_obj_btn.click(
                    delete_object,
                    inputs=[obj_id_input],
                    outputs=[object_status, objects_display]
                )
                
                update_obj_btn.click(
                    update_object,
                    inputs=[obj_id_input, new_text_input],
                    outputs=[object_status, objects_display]
                )
            
            # Tab 2: 视频分割
            with gr.Tab("2. 视频分割"):
                segment_btn = gr.Button("开始分割", variant="primary", size="lg")
                segment_status = gr.Textbox(label="分割状态", interactive=False)
                segment_result = gr.Image(label="分割结果预览")
                
                segment_btn.click(
                    segment_video,
                    inputs=[],
                    outputs=[segment_result, segment_status, segment_result]
                )
            
            # Tab 3: 帧浏览和修正
            with gr.Tab("3. 帧浏览和修正"):
                with gr.Row():
                    with gr.Column():
                        # 在这里定义frame_slider
                        frame_slider = gr.Slider(
                            minimum=0,
                            maximum=0,  # 初始值为0，会在上传视频后更新
                            step=1,
                            value=0,
                            label="帧索引",
                            info="上传视频后，请点击'浏览帧'按钮来更新滑块范围"
                        )
                        browse_btn = gr.Button("浏览帧", variant="primary")
                        frame_display = gr.Image(
                            label="当前帧",
                            type="pil",
                            interactive=True,  # 允许点击
                        )
                        frame_status = gr.Textbox(label="帧信息", interactive=False)
                    
                    with gr.Column():
                        gr.Markdown("### 添加点修正")
                        gr.Markdown("**提示**: 点击左侧图片可以自动获取坐标")
                        gr.Markdown("**点输入格式**: 对象ID,x,y（单个点）或 对象ID1,x1,y1;对象ID2,x2,y2（多个点）")
                        correction_x = gr.Number(label="X坐标", value=0, precision=0)
                        correction_y = gr.Number(label="Y坐标", value=0, precision=0)
                        correction_obj_id = gr.Textbox(
                            label="当前选择的对象ID", 
                            placeholder="例如: 1",
                            value="1"
                        )
                        points_input = gr.Textbox(
                            label="点输入（格式：对象ID,x,y 或多个点用分号分隔）", 
                            placeholder="例如: 1,100,200 或 1,100,200;2,150,250",
                            value="",
                            info="可以手动输入，或点击图片后点击'添加到输入'按钮"
                        )
                        is_positive = gr.Checkbox(label="正点（包含）", value=True)
                        frame_range = gr.Number(
                            label="处理帧范围（前后各多少帧）",
                            value=5,
                            precision=0,
                            minimum=1,
                            maximum=50,
                            info="只处理当前帧前后指定数量的帧，而不是整个视频"
                        )
                        add_to_input_btn = gr.Button("添加到输入", variant="secondary")
                        add_point_btn = gr.Button("添加点并重新识别", variant="primary")
                        correction_status = gr.Textbox(label="修正状态", interactive=False)
                
                # 定义点击图片获取坐标的函数
                def get_click_coords(evt: gr.SelectData):
                    """从图片点击事件中获取坐标"""
                    if evt is None:
                        return 0, 0
                    # evt.index 包含点击的坐标 [x, y] 或 (x, y)
                    try:
                        if isinstance(evt.index, (list, tuple)) and len(evt.index) >= 2:
                            x, y = int(evt.index[0]), int(evt.index[1])
                        else:
                            x, y = 0, 0
                    except (TypeError, ValueError, IndexError):
                        x, y = 0, 0
                    return x, y
                
                # 当用户点击图片时，更新坐标
                frame_display.select(
                    get_click_coords,
                    inputs=None,
                    outputs=[correction_x, correction_y]
                )
                
                # 添加到输入的函数
                def add_point_to_input(obj_id, x, y, current_input):
                    """将当前选择的点添加到输入字符串"""
                    if not obj_id or not obj_id.strip():
                        return current_input, "请先输入对象ID"
                    try:
                        obj_id_int = int(obj_id.strip())
                        x_int = int(x)
                        y_int = int(y)
                        new_point = f"{obj_id_int},{x_int},{y_int}"
                        if current_input and current_input.strip():
                            return f"{current_input.strip()};{new_point}", "已添加"
                        else:
                            return new_point, "已添加"
                    except ValueError:
                        return current_input, "对象ID或坐标格式错误"
                
                add_to_input_btn.click(
                    add_point_to_input,
                    inputs=[correction_obj_id, correction_x, correction_y, points_input],
                    outputs=[points_input, correction_status]
                )
                
                # 定义更新滑块最大值的函数
                def update_slider_max():
                    """更新滑块的最大值"""
                    global current_video_frames
                    if current_video_frames:
                        max_frame = max(0, len(current_video_frames) - 1)
                        try:
                            # 尝试使用 gr.update() 方法
                            return gr.update(maximum=max_frame)
                        except:
                            # 如果失败，返回一个字典
                            return {"maximum": max_frame}
                    try:
                        return gr.update(maximum=0)
                    except:
                        return {"maximum": 0}
                
                # 浏览帧的函数，同时更新显示和滑块
                browse_btn.click(
                    browse_frame,
                    inputs=[frame_slider],
                    outputs=[frame_display, frame_status, frame_slider]
                )
                
                # 当滑块值改变时，自动浏览对应帧（不更新滑块本身，避免循环）
                frame_slider.change(
                    browse_frame,
                    inputs=[frame_slider],
                    outputs=[frame_display, frame_status, frame_slider]
                )
                
                add_point_btn.click(
                    add_point_correction,
                    inputs=[frame_slider, points_input, is_positive, frame_range],
                    outputs=[frame_display, correction_status]
                )
            
            # Tab 4: 最终校验
            with gr.Tab("4. 最终校验"):
                validation_btn = gr.Button("开始最终校验", variant="primary", size="lg")
                validation_status = gr.Textbox(label="校验状态", interactive=False)
                validation_result = gr.Image(label="最终结果预览")
                
                validation_btn.click(
                    final_validation,
                    inputs=[],
                    outputs=[validation_result, validation_status]
                )
        
    
    return demo


if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="SAM3视频实例分割Gradio应用")
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="指定要使用的GPU ID（例如: 0, 1, 2）。如果不指定，默认使用GPU 1（如果有多个GPU）或GPU 0（如果只有一个GPU）"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Gradio服务端口（默认: 7860）"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Gradio服务主机地址（默认: 0.0.0.0，允许外部访问）"
    )
    
    args = parser.parse_args()
    
    # 显示GPU信息
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"\n{'='*60}")
        print(f"检测到 {num_gpus} 个GPU:")
        for i in range(num_gpus):
            gpu_name = torch.cuda.get_device_name(i)
            print(f"  GPU {i}: {gpu_name}")
        print(f"{'='*60}\n")
    
    # 初始化模型（使用指定的GPU）
    print("正在初始化SAM3模型...")
    init_model(gpu_id=args.gpu)
    
    # 创建并启动Gradio应用
    demo = create_interface()
    
    # 获取服务器IP地址（用于显示访问地址）
    import socket
    try:
        # 连接到外部地址以获取本机IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        server_ip = s.getsockname()[0]
        s.close()
    except Exception:
        server_ip = "localhost"
    
    print(f"\n{'='*60}")
    print(f"Gradio应用已启动！")
    print(f"本地访问: http://localhost:{args.port}")
    print(f"服务器访问: http://{server_ip}:{args.port}")
    print(f"{'='*60}\n")
    
    # 设置Gradio的文件上传目录环境变量（如果支持）
    os.environ.setdefault("GRADIO_TEMP_DIR", str(temp_upload_dir))
    
    # 检查端口是否可用，如果不可用则自动查找可用端口
    def find_free_port(start_port, max_attempts=10):
        """查找可用端口"""
        import socket
        for i in range(max_attempts):
            port = start_port + i
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind(('', port))
                    return port
            except OSError:
                continue
        raise OSError(f"无法在 {start_port}-{start_port + max_attempts - 1} 范围内找到可用端口")
    
    # 尝试使用指定端口，如果被占用则自动查找可用端口
    try:
        actual_port = find_free_port(args.port)
        if actual_port != args.port:
            print(f"警告: 端口 {args.port} 已被占用，使用端口 {actual_port}")
            print(f"本地访问: http://localhost:{actual_port}")
            print(f"服务器访问: http://{server_ip}:{actual_port}")
    except OSError as e:
        print(f"错误: {e}")
        actual_port = args.port  # 如果找不到，让Gradio自己处理
    
    demo.launch(
        server_name=args.host,  # 允许外部访问（绑定所有网络接口）
        server_port=actual_port,
        share=False,
        # 允许从任何来源访问（用于跨域访问）
        allowed_paths=None,
    )

