from paddleocr import PaddleOCR
import cv2
import numpy as np
import re
from collections import Counter


class EasyLegendRecognizer:
    def __init__(self):
        self.ocr = PaddleOCR(use_textline_orientation=True, lang='ch')

    def robust_ocr_parse(self, result):
        """
        正确解析PaddleOCR 3.3.0返回结果
        """
        texts = []
        confidences = []

        if not result:
            return texts, confidences

        try:
            # PaddleOCR 3.3.0 返回包含OCRResult的列表
            if result and len(result) > 0:
                ocr_result = result[0]  # 获取第一个OCRResult对象

                # 直接访问字典键
                if 'rec_texts' in ocr_result and ocr_result['rec_texts']:
                    texts = [str(text).strip() for text in ocr_result['rec_texts'] if text and str(text).strip()]

                if 'rec_scores' in ocr_result and ocr_result['rec_scores']:
                    # rec_scores可能是numpy数组，需要转换为Python列表
                    scores = ocr_result['rec_scores']
                    if hasattr(scores, 'tolist'):  # 如果是numpy数组
                        confidences = [float(score) for score in scores.tolist()]
                    else:
                        confidences = [float(score) for score in scores]

            print(f"📊 解析结果: {len(texts)}个文本, {len(confidences)}个置信度")

        except Exception as e:
            print(f"⚠️ OCR结果解析警告: {e}")

        return texts, confidences

    def fix_power_notations(self, texts):
        """
        专用次方符号修复，只处理10的n次方模式
        """
        fixed_texts = []

        # 上标数字映射
        SUPERSCRIPT_MAP = {
            '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
            '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
            '-': '⁻'
        }

        def to_superscript(num_str):
            """数字转上标"""
            return ''.join(SUPERSCRIPT_MAP[char] for char in num_str)

        for text in texts:
            original_text = text

            # 只处理一种模式：10-数字 (10-6, 10-5, 10-12等)
            pattern = r'10(-?\d+)'
            match = re.search(pattern, text)

            if match:
                exponent = match.group(1)  # 提取指数，可能是6、5、12等任意数字
                superscript_exp = to_superscript(exponent)
                replacement = f'10{superscript_exp}'
                text = text.replace(match.group(0), replacement)
                print(f"🔧 次方修复: '{match.group(0)}' -> '{replacement}'")

            fixed_texts.append(text)

        return fixed_texts

    def extract_dominant_color(self, image_path, color_tolerance=40):
        """
        直接照搬EasyOCR的颜色提取方法
        提取图像中除黑色和白色之外占比最大的颜色
        """
        # 读取图像
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
        else:
            image = image_path

        if image is None:
            raise ValueError("无法读取图像文件")

        # 转换为RGB格式
        if len(image.shape) == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # 如果是灰度图，转换为RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # 设置要忽略的颜色（黑色和白色）
        ignore_colors = [(0, 0, 0), (255, 255, 255)]

        # 将图像重塑为一维数组
        pixels = image_rgb.reshape(-1, 3)

        # 过滤掉要忽略的颜色
        filtered_pixels = []
        for pixel in pixels:
            ignore = False
            for ignore_color in ignore_colors:
                # 计算颜色距离
                color_distance = np.sqrt(np.sum((pixel - ignore_color) ** 2))
                if color_distance <= color_tolerance:
                    ignore = True
                    break
            if not ignore:
                filtered_pixels.append(tuple(pixel))

        # 如果没有找到除黑色和白色之外的颜色，返回黑色
        if not filtered_pixels:
            return (0, 0, 0)

        # 统计颜色频率
        color_counter = Counter(filtered_pixels)

        # 找到出现次数最多的颜色
        dominant_color = color_counter.most_common(1)[0][0]

        return dominant_color

    def rgb_to_hex(self, rgb):
        """
        将RGB颜色转换为十六进制
        """
        return '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])

    def extract_legend(self, image_path):
        """
        兼容 LegendDetectionPipeline 的接口方法
        返回: (texts, colors) 元组
        """
        # 提取文本
        texts = self.extract_legend_text(image_path)

        # 使用EasyOCR的颜色提取方法
        colors = self.extract_colors(image_path, len(texts))

        return texts, colors

    def extract_colors(self, image_path, text_count):
        """
        使用EasyOCR方法提取颜色
        """
        colors = []

        try:
            # 对每个图例使用EasyOCR的颜色提取方法
            for i in range(text_count):
                dominant_color_rgb = self.extract_dominant_color(image_path)
                color_hex = self.rgb_to_hex(dominant_color_rgb)
                colors.append(color_hex)
                print(f"🎨 图例 {i + 1} 提取颜色: {color_hex} (RGB: {dominant_color_rgb})")

        except Exception as e:
            print(f"颜色提取错误: {e}")
            # 如果颜色提取失败，返回默认颜色
            colors = ["#000000"] * text_count

        return colors

    def improved_preprocess_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            print("❌ 无法读取图像")
            return None

        print(f"📏 原始图像尺寸: {img.shape}")

        # 保存原始图像用于对比
        cv2.imwrite("debug_original.jpg", img)

        # 1. 转换为灰度图进行专门处理
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. 尝试多种预处理方法
        # 方法A: 自适应阈值
        binary_adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        # 方法B: Otsu阈值
        _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 方法C: 直接使用灰度图（不二值化）
        gray_enhanced = cv2.equalizeHist(gray)

        # 保存各种预处理结果
        cv2.imwrite("debug_binary_adaptive.jpg", binary_adaptive)
        cv2.imwrite("debug_binary_otsu.jpg", binary_otsu)
        cv2.imwrite("debug_gray_enhanced.jpg", gray_enhanced)

        print("💾 已保存各种预处理图像用于调试")

        # 选择效果最好的预处理方法（这里先用自适应阈值）
        enhanced = cv2.cvtColor(binary_adaptive, cv2.COLOR_GRAY2BGR)

        # 4. 保持边框处理
        border_size = 50
        bordered = cv2.copyMakeBorder(enhanced, border_size, border_size,
                                      border_size, border_size,
                                      cv2.BORDER_CONSTANT, value=[255, 255, 255])

        cv2.imwrite("debug_final_preprocess.jpg", bordered)
        return bordered

    def extract_legend_text(self, image_path):
        # 使用改进的预处理
        processed_img = self.improved_preprocess_image(image_path)
        if processed_img is None:
            return []

        # 保存预处理后的图片用于调试
        cv2.imwrite("debug_improved_preprocess.jpg", processed_img)
        print("💾 已保存改进的预处理图片: debug_improved_preprocess.jpg")

        # 使用预处理后的图片进行OCR
        result = self.ocr.predict(processed_img)

        # 使用新的解析方法
        texts, confidences = self.robust_ocr_parse(result)

        if not texts:
            print("❌ OCR没有识别到任何文字")
            return []

        # 原始识别结果
        print("🔍 OCR原始识别结果:")
        for i, (text, confidence) in enumerate(zip(texts, confidences), 1):
            print(f"  {i}. '{text}' | 置信度: {confidence:.3f}")

        # 【新增】专用次方修复
        fixed_texts = self.fix_power_notations(texts)

        # 过滤和返回
        legends = []
        for text, confidence in zip(fixed_texts, confidences):
            if text and len(text.strip()) > 0 and confidence > 0.85:  # 降低置信度阈值
                legends.append(text)

        print("🔄 次方修复后结果:")
        for i, text in enumerate(legends, 1):
            print(f"  {i}. '{text}'")

        return legends


if __name__ == "__main__":
    recognizer = EasyLegendRecognizer()

    # 测试完整的图例提取
    texts, colors = recognizer.extract_legend("temp_crops/legend_crop_sd2kh_mv.jpg")

    if texts:
        print("✅ 识别到的图例：")
        for i, (text, color) in enumerate(zip(texts, colors), 1):
            print(f"{i}. 文本: '{text}' | 颜色: {color}")
    else:
        print("❌ 未识别到任何图例")