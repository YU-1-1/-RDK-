#!/usr/bin/env python3
"""
视觉参数调试工具 - 多方案版

支持多种识别方案：
1. 二值化阈值法 (binary) - 传统的灰度阈值
2. 自适应阈值法 (adaptive) - 自适应局部阈值
3. Canny边缘检测 (canny) - 边缘检测+轮廓
4. HSV颜色空间 (hsv) - 基于HSV颜色过滤
5. LAB颜色空间 (lab) - 基于LAB颜色过滤
6. 模板匹配 (template) - 基于形状的模板匹配
7. 霍夫变换 (hough) - 检测直线/矩形

使用方法：
  python3 vision_tuner.py

快捷键：
  1-7 : 切换识别方案
  [ / ] : 减小/增加参数1
  - / = : 减小/增加参数2
  9 / 0 : 减小/增加参数3
  , / . : 减小/增加参数4
  s : 保存当前参数
  q / ESC : 退出
"""

import cv2
import numpy as np
import json
import os

os.environ['QT_QPA_PLATFORM'] = 'xcb'


class DetectionMethod:
    """检测方法基类"""
    def __init__(self, name, params):
        self.name = name
        self.params = params
    
    def detect(self, image):
        raise NotImplementedError


class BinaryMethod(DetectionMethod):
    """二值化阈值法"""
    def __init__(self):
        super().__init__("二值化阈值", {
            'threshold': 60,
            'min_area': 200,
            'max_area': 20000,
            'kernel_size': 7,
        })
    
    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, self.params['threshold'], 255, cv2.THRESH_BINARY_INV)
        
        kernel = np.ones((self.params['kernel_size'], self.params['kernel_size']), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return self._process_contours(contours, image.shape), binary, gray
    
    def _process_contours(self, contours, shape):
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.params['min_area'] < area < self.params['max_area']:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    rect = cv2.minAreaRect(contour)
                    angle = rect[2]
                    if rect[1][0] < rect[1][1]:
                        angle += 90
                    candidates.append({
                        'center': (cx, cy),
                        'contour': contour,
                        'area': area,
                        'angle': angle,
                        'rect': rect
                    })
        
        if candidates:
            candidates.sort(key=lambda x: x['area'], reverse=True)
            return [candidates[0]]
        return []


class AdaptiveMethod(DetectionMethod):
    """自适应阈值法"""
    def __init__(self):
        super().__init__("自适应阈值", {
            'block_size': 11,
            'c': 2,
            'min_area': 200,
            'max_area': 20000,
        })
    
    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        block_size = self.params['block_size']
        if block_size % 2 == 0:
            block_size += 1
        
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, block_size, self.params['c'])
        
        kernel = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return self._process_contours(contours), binary, gray
    
    def _process_contours(self, contours):
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.params['min_area'] < area < self.params['max_area']:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    rect = cv2.minAreaRect(contour)
                    angle = rect[2]
                    if rect[1][0] < rect[1][1]:
                        angle += 90
                    candidates.append({
                        'center': (cx, cy),
                        'contour': contour,
                        'area': area,
                        'angle': angle,
                        'rect': rect
                    })
        
        if candidates:
            candidates.sort(key=lambda x: x['area'], reverse=True)
            return [candidates[0]]
        return []


class CannyMethod(DetectionMethod):
    """Canny边缘检测法"""
    def __init__(self):
        super().__init__("Canny边缘", {
            'low_threshold': 50,
            'high_threshold': 150,
            'min_area': 200,
            'max_area': 20000,
        })
    
    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self.params['low_threshold'], self.params['high_threshold'])
        
        kernel = np.ones((5, 5), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        edges = cv2.erode(edges, kernel, iterations=1)
        
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return self._process_contours(contours), edges, gray
    
    def _process_contours(self, contours):
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.params['min_area'] < area < self.params['max_area']:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    rect = cv2.minAreaRect(contour)
                    angle = rect[2]
                    if rect[1][0] < rect[1][1]:
                        angle += 90
                    candidates.append({
                        'center': (cx, cy),
                        'contour': contour,
                        'area': area,
                        'angle': angle,
                        'rect': rect
                    })
        
        if candidates:
            candidates.sort(key=lambda x: x['area'], reverse=True)
            return [candidates[0]]
        return []


class CannyCenterMethod(DetectionMethod):
    """Canny边框中心点检测 - 针对小方块优化"""
    def __init__(self):
        super().__init__("Canny中心点", {
            'canny_low': 20,       # 降低阈值，检测更弱的边缘
            'canny_high': 80,      # 降低高阈值
            'min_area': 100,       # 降低最小面积，检测更小的方块
            'max_area': 50000,
            'blur_size': 3,        # 减小模糊核，保留更多细节
            'dilate_iter': 1,      # 减少膨胀次数
            'approx_eps': 5,       # 降低多边形近似精度
            'min_rect_ratio': 0.5, # 降低矩形度要求
            'max_aspect': 3.0,     # 放宽宽高比限制
        })
    
    def detect(self, image):
        # 1. 转为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 2. 轻微高斯模糊去噪（使用更小的核）
        blur_size = self.params['blur_size']
        if blur_size % 2 == 0:
            blur_size += 1
        blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
        
        # 3. Canny边缘检测（使用更低的阈值）
        edges = cv2.Canny(blurred, self.params['canny_low'], self.params['canny_high'])
        
        # 4. 轻微形态学处理连接边缘
        kernel = np.ones((3, 3), np.uint8)  # 使用更小的核
        edges = cv2.dilate(edges, kernel, iterations=self.params['dilate_iter'])
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # 5. 查找轮廓（使用RETR_TREE可以获取嵌套轮廓）
        contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # 6. 筛选轮廓
        candidates = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            
            # 面积筛选
            if self.params['min_area'] < area < self.params['max_area']:
                # 获取最小外接矩形
                rect = cv2.minAreaRect(contour)
                box = cv2.boxPoints(rect)
                box = np.int32(box)
                box_area = cv2.contourArea(box)
                
                if box_area > 0:
                    # 计算矩形度
                    rect_ratio = area / box_area
                    
                    # 计算宽高比
                    w, h = rect[1]
                    aspect = max(w, h) / min(w, h) if min(w, h) > 0 else 999
                    
                    # 多边形近似
                    epsilon = self.params['approx_eps']
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    
                    # 筛选条件（放宽要求）
                    if rect_ratio > self.params['min_rect_ratio'] and aspect < self.params['max_aspect']:
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            
                            # 计算角度
                            angle = rect[2]
                            if w < h:
                                angle += 90
                            
                            candidates.append({
                                'center': (cx, cy),
                                'contour': contour,
                                'approx': approx,
                                'area': area,
                                'angle': angle,
                                'rect': rect,
                                'rect_ratio': rect_ratio,
                                'aspect': aspect,
                                'box': box,
                                'hierarchy': hierarchy[0][i] if hierarchy is not None else None
                            })
        
        # 7. 选择最佳候选
        if candidates:
            # 优先选择面积适中、矩形度高的
            # 对于小方块，优先选择接近正方形的
            candidates.sort(key=lambda x: (
                x['rect_ratio'],  # 矩形度高的优先
                -abs(x['aspect']-1),  # 接近正方形的优先
                -x['area']  # 面积大的优先（避免噪声）
            ), reverse=True)
            
            best = candidates[0]
            
            # 创建可视化图像
            vis_image = image.copy()
            # 绘制所有候选（半透明）
            for c in candidates[:3]:
                cv2.drawContours(vis_image, [c['box']], 0, (255, 255, 0), 1)
            # 绘制最佳候选
            cv2.drawContours(vis_image, [best['box']], 0, (0, 255, 0), 2)
            cv2.circle(vis_image, best['center'], 6, (0, 0, 255), -1)
            if len(best['approx']) >= 4:
                cv2.drawContours(vis_image, [best['approx']], 0, (255, 0, 0), 1)
            
            # 添加文字信息
            info_text = f"Area:{best['area']:.0f} R:{best['rect_ratio']:.2f} A:{best['aspect']:.2f}"
            cv2.putText(vis_image, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            return [{
                'center': best['center'],
                'contour': best['contour'],
                'area': best['area'],
                'angle': best['angle'],
                'rect': best['rect']
            }], vis_image, edges
        
        # 没有检测到，返回边缘图像
        return [], edges, gray


class CannyColorMethod(DetectionMethod):
    """Canny + 颜色过滤 - 专门用于检测黑色顶面"""
    def __init__(self):
        super().__init__("Canny+颜色", {
            'canny_low': 50,
            'canny_high': 150,
            'v_max': 80,           # HSV中V通道最大值（黑色）
            'l_max': 80,           # LAB中L通道最大值（亮度）
            'min_area': 200,
            'max_area': 20000,
        })
    
    def detect(self, image):
        # 1. Canny边缘检测
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self.params['canny_low'], self.params['canny_high'])
        
        # 2. 颜色过滤 - 只保留黑色区域
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # HSV: V通道低的是黑色
        hsv_mask = hsv[:, :, 2] < self.params['v_max']
        # LAB: L通道低的是黑色
        lab_mask = lab[:, :, 0] < self.params['l_max']
        
        # 组合颜色掩码
        color_mask = hsv_mask & lab_mask
        color_mask = color_mask.astype(np.uint8) * 255
        
        # 3. 边缘和颜色组合：只保留黑色区域的边缘
        combined = cv2.bitwise_and(edges, color_mask)
        
        # 4. 形态学处理
        kernel = np.ones((5, 5), np.uint8)
        combined = cv2.dilate(combined, kernel, iterations=1)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        
        # 5. 查找轮廓
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 6. 处理轮廓
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.params['min_area'] < area < self.params['max_area']:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    # 验证中心点是否是黑色
                    if color_mask[cy, cx] > 128:
                        rect = cv2.minAreaRect(contour)
                        angle = rect[2]
                        if rect[1][0] < rect[1][1]:
                            angle += 90
                        candidates.append({
                            'center': (cx, cy),
                            'contour': contour,
                            'area': area,
                            'angle': angle,
                            'rect': rect
                        })
        
        if candidates:
            candidates.sort(key=lambda x: x['area'], reverse=True)
            return [candidates[0]], combined, color_mask
        
        return [], combined, color_mask


class BlackTopMethod(DetectionMethod):
    """专门检测黑色顶面 - 基于轮廓嵌套"""
    def __init__(self):
        super().__init__("黑色顶面", {
            'threshold': 100,      # 二值化阈值
            'v_max': 100,          # HSV亮度阈值
            'min_area': 200,
            'max_area': 20000,
            'edge_margin': 10,     # 边缘边距
        })
    
    def detect(self, image):
        # 1. 获取黑色区域
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 方法1：HSV中V通道低的区域
        black_mask = hsv[:, :, 2] < self.params['v_max']
        black_mask = black_mask.astype(np.uint8) * 255
        
        # 方法2：灰度图中暗的区域
        _, dark_mask = cv2.threshold(gray, self.params['threshold'], 255, cv2.THRESH_BINARY_INV)
        
        # 组合两种方法
        combined_mask = cv2.bitwise_and(black_mask, dark_mask)
        
        # 形态学处理
        kernel = np.ones((7, 7), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 处理轮廓
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.params['min_area'] < area < self.params['max_area']:
                # 计算轮廓的圆形度/矩形度
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    
                    # 获取最小外接矩形
                    rect = cv2.minAreaRect(contour)
                    box = cv2.boxPoints(rect)
                    box_area = cv2.contourArea(box)
                    
                    if box_area > 0:
                        rect_ratio = area / box_area  # 矩形度，接近1表示是矩形
                        
                        # 筛选接近矩形的轮廓
                        if rect_ratio > 0.7:
                            M = cv2.moments(contour)
                            if M["m00"] != 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                
                                angle = rect[2]
                                if rect[1][0] < rect[1][1]:
                                    angle += 90
                                
                                candidates.append({
                                    'center': (cx, cy),
                                    'contour': contour,
                                    'area': area,
                                    'angle': angle,
                                    'rect': rect,
                                    'rect_ratio': rect_ratio,
                                    'circularity': circularity
                                })
        
        if candidates:
            # 按矩形度排序，选择最像矩形的
            candidates.sort(key=lambda x: x['rect_ratio'], reverse=True)
            return [candidates[0]], combined_mask, gray
        
        return [], combined_mask, gray


class HSVMethod(DetectionMethod):
    """HSV颜色空间法"""
    def __init__(self):
        super().__init__("HSV颜色", {
            'h_min': 0,
            'h_max': 180,
            's_min': 0,
            's_max': 255,
            'v_min': 0,
            'v_max': 50,
            'min_area': 200,
            'max_area': 20000,
        })
    
    def detect(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        lower = np.array([self.params['h_min'], self.params['s_min'], self.params['v_min']])
        upper = np.array([self.params['h_max'], self.params['s_max'], self.params['v_max']])
        
        mask = cv2.inRange(hsv, lower, upper)
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return self._process_contours(contours), mask, gray
    
    def _process_contours(self, contours):
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.params['min_area'] < area < self.params['max_area']:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    rect = cv2.minAreaRect(contour)
                    angle = rect[2]
                    if rect[1][0] < rect[1][1]:
                        angle += 90
                    candidates.append({
                        'center': (cx, cy),
                        'contour': contour,
                        'area': area,
                        'angle': angle,
                        'rect': rect
                    })
        
        if candidates:
            candidates.sort(key=lambda x: x['area'], reverse=True)
            return [candidates[0]]
        return []


class LABMethod(DetectionMethod):
    """LAB颜色空间法 - 对亮度变化更鲁棒"""
    def __init__(self):
        super().__init__("LAB颜色", {
            'l_min': 0,
            'l_max': 100,
            'a_min': 128,
            'a_max': 255,
            'b_min': 128,
            'b_max': 255,
            'min_area': 200,
            'max_area': 20000,
        })
    
    def detect(self, image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        lower = np.array([self.params['l_min'], self.params['a_min'], self.params['b_min']])
        upper = np.array([self.params['l_max'], self.params['a_max'], self.params['b_max']])
        
        mask = cv2.inRange(lab, lower, upper)
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return self._process_contours(contours), mask, gray
    
    def _process_contours(self, contours):
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.params['min_area'] < area < self.params['max_area']:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    rect = cv2.minAreaRect(contour)
                    angle = rect[2]
                    if rect[1][0] < rect[1][1]:
                        angle += 90
                    candidates.append({
                        'center': (cx, cy),
                        'contour': contour,
                        'area': area,
                        'angle': angle,
                        'rect': rect
                    })
        
        if candidates:
            candidates.sort(key=lambda x: x['area'], reverse=True)
            return [candidates[0]]
        return []


class HoughMethod(DetectionMethod):
    """霍夫变换法 - 检测矩形"""
    def __init__(self):
        super().__init__("霍夫变换", {
            'threshold': 50,
            'min_line_length': 30,
            'max_line_gap': 10,
            'min_area': 200,
            'max_area': 20000,
        })
    
    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, self.params['threshold'],
                                minLineLength=self.params['min_line_length'],
                                maxLineGap=self.params['max_line_gap'])
        
        # 创建线条图像
        line_img = np.zeros_like(gray)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(line_img, (x1, y1), (x2, y2), 255, 2)
        
        kernel = np.ones((5, 5), np.uint8)
        line_img = cv2.dilate(line_img, kernel, iterations=2)
        
        contours, _ = cv2.findContours(line_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return self._process_contours(contours), line_img, gray
    
    def _process_contours(self, contours):
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.params['min_area'] < area < self.params['max_area']:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    rect = cv2.minAreaRect(contour)
                    angle = rect[2]
                    if rect[1][0] < rect[1][1]:
                        angle += 90
                    candidates.append({
                        'center': (cx, cy),
                        'contour': contour,
                        'area': area,
                        'angle': angle,
                        'rect': rect
                    })
        
        if candidates:
            candidates.sort(key=lambda x: x['area'], reverse=True)
            return [candidates[0]]
        return []


class VisionTuner:
    def __init__(self):
        self.window_name = "Vision Tuner - 多方案版"
        
        # 所有检测方法
        self.methods = [
            BinaryMethod(),      # 1
            AdaptiveMethod(),    # 2
            CannyMethod(),       # 3
            CannyCenterMethod(), # 4 - Canny边框中心点（推荐！）
            CannyColorMethod(),  # 5 - Canny+颜色组合
            BlackTopMethod(),    # 6 - 专门检测黑色顶面
            HSVMethod(),         # 7
            LABMethod(),         # 8
            HoughMethod(),       # 9
        ]
        self.current_method_idx = 0
        
        self.load_params()
        
        print("=" * 70)
        print("视觉参数调试工具 - 多方案版")
        print("=" * 70)
        print("\n可用识别方案：")
        for i, method in enumerate(self.methods, 1):
            marker = ""
            if method.name == "Canny中心点":
                marker = " <- 推荐！利用边框检测中心"
            elif method.name == "Canny+颜色":
                marker = " <- 推荐用于黑白方块"
            elif method.name == "黑色顶面":
                marker = " <- 专门检测黑色顶面"
            print(f"  {i}. {method.name}{marker}")
        print("\n快捷键：")
        print("  1-9    : 切换识别方案")
        print("  [ / ]  : 减小/增加参数1")
        print("  - / =  : 减小/增加参数2")
        print("  9 / 0  : 减小/增加参数3")
        print("  , / .  : 减小/增加参数4")
        print("  s      : 保存当前参数")
        print("  q/ESC  : 退出")
        print("=" * 70)
    
    def get_current_method(self):
        return self.methods[self.current_method_idx]
    
    def load_params(self):
        """加载保存的参数"""
        try:
            with open('vision_params_multi.json', 'r') as f:
                data = json.load(f)
                for i, method in enumerate(self.methods):
                    if str(i) in data:
                        method.params.update(data[str(i)])
                print("已加载保存的参数")
        except FileNotFoundError:
            print("使用默认参数")
    
    def save_params(self):
        """保存当前参数"""
        data = {}
        for i, method in enumerate(self.methods):
            data[str(i)] = method.params
        
        with open('vision_params_multi.json', 'w') as f:
            json.dump(data, f, indent=2)
        
        print("\n" + "=" * 70)
        print("参数已保存到 vision_params_multi.json")
        print("=" * 70)
    
    def draw_detection(self, image, detected):
        """绘制检测结果"""
        display = image.copy()
        
        for block in detected:
            cv2.drawContours(display, [block['contour']], -1, (0, 255, 0), 2)
            cv2.circle(display, block['center'], 5, (0, 0, 255), -1)
            
            box = cv2.boxPoints(block['rect'])
            box = np.int32(box)
            cv2.drawContours(display, [box], 0, (255, 0, 0), 2)
            
            cx, cy = block['center']
            info_lines = [
                f"Area: {block['area']:.0f}",
                f"Angle: {block['angle']:.1f}"
            ]
            
            for i, text in enumerate(info_lines):
                cv2.putText(display, text, (cx + 15, cy + i * 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        return display
    
    def create_info_panel(self, detected, width=400):
        """创建信息面板"""
        panel = np.zeros((480, width, 3), dtype=np.uint8)
        
        y = 30
        line_height = 20
        
        method = self.get_current_method()
        
        cv2.putText(panel, f"方案: {method.name}", (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y += line_height * 2
        
        cv2.putText(panel, "=== 当前参数 ===", (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        y += line_height * 2
        
        param_names = list(method.params.keys())
        for i, name in enumerate(param_names[:4]):
            value = method.params[name]
            text = f"{name:12s}: {value:4d}  ({i+1})"
            cv2.putText(panel, text, (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            y += line_height
        
        y += line_height
        cv2.putText(panel, "=== 检测结果 ===", (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        y += line_height * 2
        
        if detected:
            block = detected[0]
            result_text = [
                f"Status: DETECTED",
                f"Center: ({block['center'][0]}, {block['center'][1]})",
                f"Area: {block['area']:.0f}",
                f"Angle: {block['angle']:.1f} deg",
            ]
            color = (0, 255, 0)
        else:
            result_text = ["Status: NOT DETECTED"]
            color = (0, 0, 255)
        
        for text in result_text:
            cv2.putText(panel, text, (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            y += line_height
        
        y += line_height * 2
        cv2.putText(panel, "1-6:切换方案 s:保存 q:退出", (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        
        return panel
    
    def handle_key(self, key):
        """处理按键"""
        method = self.get_current_method()
        param_names = list(method.params.keys())
        
        # 切换方案
        if ord('1') <= key <= ord('9'):
            idx = key - ord('1')
            if idx < len(self.methods):
                self.current_method_idx = idx
                print(f"\n切换到方案 {idx + 1}: {self.methods[idx].name}")
                return True
        
        # 调整参数1
        if key == ord('[') and len(param_names) > 0:
            name = param_names[0]
            method.params[name] = max(0, method.params[name] - 5)
            print(f"  {name}: {method.params[name]}")
            return True
        elif key == ord(']') and len(param_names) > 0:
            name = param_names[0]
            method.params[name] = min(255, method.params[name] + 5)
            print(f"  {name}: {method.params[name]}")
            return True
        
        # 调整参数2
        if key == ord('-') and len(param_names) > 1:
            name = param_names[1]
            method.params[name] = max(0, method.params[name] - 10)
            print(f"  {name}: {method.params[name]}")
            return True
        elif key == ord('=') and len(param_names) > 1:
            name = param_names[1]
            method.params[name] = min(1000, method.params[name] + 10)
            print(f"  {name}: {method.params[name]}")
            return True
        
        # 调整参数3
        if key == ord('9') and len(param_names) > 2:
            name = param_names[2]
            method.params[name] = max(0, method.params[name] - 100)
            print(f"  {name}: {method.params[name]}")
            return True
        elif key == ord('0') and len(param_names) > 2:
            name = param_names[2]
            method.params[name] = min(50000, method.params[name] + 100)
            print(f"  {name}: {method.params[name]}")
            return True
        
        # 调整参数4
        if key == ord(',') and len(param_names) > 3:
            name = param_names[3]
            method.params[name] = max(1, method.params[name] - 2)
            print(f"  {name}: {method.params[name]}")
            return True
        elif key == ord('.') and len(param_names) > 3:
            name = param_names[3]
            method.params[name] = min(50, method.params[name] + 2)
            print(f"  {name}: {method.params[name]}")
            return True
        
        return False
    
    def run(self):
        """主循环"""
        print("\n尝试打开相机...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("无法打开相机，尝试使用D435...")
            try:
                from detection.d435_camera import D435Camera
                camera = D435Camera(width=640, height=480, fps=30)
                use_d435 = True
                print("D435相机已启动")
            except Exception as e:
                print(f"D435相机启动失败: {e}")
                print("请检查相机连接")
                return
        else:
            use_d435 = False
            print("普通相机已启动")
        
        print("\n开始调试...")
        print(f"当前方案: {self.get_current_method().name}")
        
        # 创建窗口
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1200, 600)
        
        running = True
        
        while running:
            if use_d435:
                color_image, depth_image = camera.get_frames()
                if color_image is None:
                    continue
                frame = color_image
            else:
                ret, frame = cap.read()
                if not ret:
                    continue
            
            # 使用当前方法检测
            method = self.get_current_method()
            detected, processed, gray = method.detect(frame)
            
            display = self.draw_detection(frame, detected)
            info_panel = self.create_info_panel(detected)
            
            # 转换为彩色图
            if len(processed.shape) == 2:
                processed_color = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            else:
                processed_color = processed
            gray_color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            
            # 调整大小
            h, w = frame.shape[:2]
            info_panel_resized = cv2.resize(info_panel, (w, h))
            
            # 组合图像
            top_row = np.hstack([display, processed_color])
            bottom_row = np.hstack([gray_color, info_panel_resized])
            combined = np.vstack([top_row, bottom_row])
            
            cv2.imshow(self.window_name, combined)
            
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q') or key == 27:
                running = False
            elif key == ord('s'):
                self.save_params()
            else:
                self.handle_key(key)
        
        if use_d435:
            camera.stop()
        else:
            cap.release()
        cv2.destroyAllWindows()
        
        print("\n程序已退出")


def main():
    tuner = VisionTuner()
    tuner.run()


if __name__ == "__main__":
    main()
