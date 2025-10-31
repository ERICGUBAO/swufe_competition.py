import cv2
import numpy as np
import os
import tempfile


class LegendDetectionPipeline:
    def __init__(self):
        # 初始化图例提取器 - 创建实例而不是引用类
        from src.legends.my_paddleocr import EasyLegendRecognizer
        self.legend_extractor = EasyLegendRecognizer()  # 注意这里的括号，创建实例
        print("✓ LegendDetectionPipeline 初始化完成")

    def detect_crop_legend_region(self, image_path, threshold=0.3):
        """使用YOLO检测图例区域并裁剪出来"""
        # 动态导入，避免循环导入
        from src.legends.yolo_cuda import recognize

        print(f"开始检测图例区域: {image_path}")

        # 使用recognize函数进行检测
        results = recognize(image_path, threshold)

        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")

        height, width, _ = img.shape
        cropped_regions = []

        # 处理检测结果
        for i, result in enumerate(results):
            bbox = result['bbox']
            if len(bbox) >= 4:
                x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
            else:
                print(f"警告: 无效的边界框格式: {bbox}")
                continue

            # 确保坐标在图像范围内
            x = max(0, x)
            y = max(0, y)
            w = min(w, width - x)
            h = min(h, height - y)

            # 裁剪区域
            if w > 0 and h > 0:
                cropped_region = img[y:y + h, x:x + w]
                cropped_regions.append({
                    'image': cropped_region,
                    'bbox': (x, y, w, h),
                    'score': result['score']
                })

                print(f"检测到图例区域 {i + 1}: 位置({x}, {y}), 尺寸({w}, {h}), 置信度: {result['score']:.2f}")
            else:
                print(f"警告: 无效的裁剪区域尺寸: {w}x{h}")

        return cropped_regions

    def save_temp_image(self, image_array):
        """将图像数组保存为临时文件"""
        # 创建临时目录
        temp_dir = "temp_crops"
        os.makedirs(temp_dir, exist_ok=True)

        # 生成临时文件名
        temp_file = tempfile.NamedTemporaryFile(
            suffix='.jpg',
            prefix='legend_crop_',
            dir=temp_dir,
            delete=False
        )
        temp_path = temp_file.name

        # 保存图像
        success = cv2.imwrite(temp_path, image_array)
        if success:
            print(f"临时图像已保存: {temp_path}")
        else:
            print(f"警告: 保存临时图像失败: {temp_path}")

        return temp_path

    def process_image_pipeline(self, image_path, yolo_threshold=0.3):
        """完整的处理流程：YOLO检测 -> 裁剪 -> 图例提取"""
        print("=" * 60)
        print("开始处理图像:", image_path)
        print("=" * 60)

        # 步骤1: 使用YOLO检测图例区域
        print("步骤1: 使用YOLO检测图例区域...")
        cropped_regions = self.detect_crop_legend_region(image_path, yolo_threshold)

        if not cropped_regions:
            print("未检测到图例区域")
            return []

        print(f"检测到 {len(cropped_regions)} 个图例区域")

        all_results = []

        # 步骤2: 对每个裁剪区域进行图例提取
        for i, region in enumerate(cropped_regions):
            print(f"\n步骤2: 处理第 {i + 1} 个图例区域...")

            # 保存裁剪区域为临时文件
            temp_path = self.save_temp_image(region['image'])

            try:
                # 步骤3: 使用OCR提取图例信息
                print("步骤3: 使用OCR提取图例文本和颜色...")

                # 修正：调用实例方法，而不是类方法
                texts, colors = self.legend_extractor.extract_legend(temp_path)

                # 收集结果
                result = {
                    'region_id': i + 1,
                    'bbox': region['bbox'],
                    'confidence': region['score'],
                    'texts': texts,
                    'colors': colors,
                    'crop_path': temp_path
                }

                all_results.append(result)

                # 显示结果
                print(f"\n图例区域 {i + 1} 提取结果:")
                print("-" * 40)
                if texts and colors:
                    for j, (text, color) in enumerate(zip(texts, colors)):
                        print(f"  {j + 1}. 颜色: {color}, 文本: {text}")
                else:
                    print("  未检测到文本和颜色信息")

            except Exception as e:
                print(f"处理图例区域 {i + 1} 时出错: {e}")
                import traceback
                traceback.print_exc()  # 打印详细错误信息

                # 即使出错也返回基本结果
                all_results.append({
                    'region_id': i + 1,
                    'bbox': region['bbox'],
                    'confidence': region['score'],
                    'texts': ["未知图例"],
                    'colors': ["#000000"],
                    'crop_path': temp_path,
                    'error': str(e)
                })
            finally:
                # 可选: 清理临时文件
                # if os.path.exists(temp_path):
                #     os.unlink(temp_path)
                pass

        return all_results
    
    def visualize_all_results(self, image_path, results, save_path=None):
        """可视化所有结果"""
        import matplotlib.pyplot as plt
        
        # 读取原始图像
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 创建可视化
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 左侧: 显示YOLO检测结果
        detection_img = img_rgb.copy()
        for result in results:
            x, y, w, h = result['bbox']
            cv2.rectangle(detection_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
            label = f'Legend {result["region_id"]}: {result["confidence"]:.2f}'
            cv2.putText(detection_img, label, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        axes[0].imshow(detection_img)
        axes[0].set_title('YOLO图例检测结果')
        axes[0].axis('off')
        
        # 右侧: 显示提取的图例信息
        axes[1].axis('off')
        axes[1].set_title('提取的图例信息')
        
        y_pos = 0.9
        for result in results:
            axes[1].text(0.05, y_pos, f"图例区域 {result['region_id']}:", 
                        transform=axes[1].transAxes, fontsize=12, fontweight='bold')
            y_pos -= 0.08
            
            if result['texts'] and result['colors']:
                for text, color in zip(result['texts'], result['colors']):
                    axes[1].add_patch(plt.Rectangle((0.1, y_pos-0.03), 0.1, 0.05, 
                                              facecolor=color, transform=axes[1].transAxes))
                    axes[1].text(0.25, y_pos, f"{text} - {color}", 
                              transform=axes[1].transAxes, fontsize=10, verticalalignment='center')
                    y_pos -= 0.06
            else:
                axes[1].text(0.1, y_pos, "只检测到黑色: #000000", 
                          transform=axes[1].transAxes, fontsize=10)
                y_pos -= 0.06
            y_pos -= 0.02
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"结果已保存到: {save_path}")
        plt.show()

def main():
    # 初始化处理管道
    pipeline = LegendDetectionPipeline()
    
    # 图像路径
    image_path = "1.jpg"  # 替换为您的图像路径
    
    try:
        # 执行完整的处理流程
        results = pipeline.process_image_pipeline(image_path, yolo_threshold=0.3)
        
        # 输出最终总结
        print("\n" + "=" * 60)
        print("处理完成总结")
        print("=" * 60)
        
        if results:
            for result in results:
                print(f"\n图例区域 {result['region_id']}:")
                print(f"  位置: {result['bbox']}")
                print(f"  置信度: {result['confidence']:.2f}")
                if result['texts'] and result['colors']:
                    for text, color in zip(result['texts'], result['colors']):
                        print(f"  → 颜色: {color}, 文本: {text}")
                else:
                    print("  → 只检测到黑色: #000000")
        else:
            print("未找到任何图例信息")
        
        # 可视化结果
        pipeline.visualize_all_results(image_path, results, "final_result.png")
        
    except Exception as e:
        print(f"处理过程中出错: {e}")

if __name__ == "__main__":
    main()