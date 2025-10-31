import cv2
import numpy as np
import os

# 模型路径配置
onnx_model_path = os.path.abspath("models/best.onnx")
input_shape = (640, 640)
model_classify = ["legend"]

# 全局变量，但不立即初始化
net = None
model_loaded = False
load_error = None


def load_model():
    """延迟加载模型，避免导入时崩溃"""
    global net, model_loaded, load_error

    if model_loaded:
        return net is not None

    try:
        print(f"正在加载ONNX模型: {onnx_model_path}")

        # 检查模型文件是否存在
        if not os.path.exists(onnx_model_path):
            load_error = f"模型文件不存在: {onnx_model_path}"
            print(f"✗ {load_error}")
            return False

        # 加载模型
        net = cv2.dnn.readNetFromONNX(onnx_model_path)

        # 检查CUDA可用性，如果不可用则使用CPU
        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            print("✓ 检测到CUDA，使用GPU加速")
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        else:
            print("⚠ CUDA不可用，使用CPU推理")
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        model_loaded = True
        print("✓ ONNX模型加载成功")
        return True

    except Exception as e:
        load_error = str(e)
        print(f"✗ 模型加载失败: {e}")
        net = None
        model_loaded = False
        return False


def recognize(img_path, threshold=0.5):
    """识别图像中的图例"""
    # 确保模型已加载
    if not load_model():
        error_msg = f"模型未加载: {load_error}" if load_error else "模型未加载"
        print(f"✗ 无法进行识别: {error_msg}")
        return []

    # 读取图像
    img = cv2.imread(img_path)
    if img is None:
        print(f"✗ 无法读取图像: {img_path}")
        return []

    try:
        # 准备YOLO输入
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, input_shape, swapRB=True, crop=False)
        net.setInput(blob)

        # 前向传播
        output = net.forward()
        output = output.transpose((0, 2, 1))

        height, width, _ = img.shape
        x_factor, y_factor = width / input_shape[0], height / input_shape[1]

        classifys, scores, boxes = [], [], []
        for i in range(output[0].shape[0]):
            box = output[0][i]
            _, _, _, max_idx = cv2.minMaxLoc(box[4:])
            class_id = max_idx[1]
            score = box[4:][class_id]
            if score > threshold:
                scores.append(score)
                classifys.append(model_classify[int(class_id)])
                x, y, w, h = box[0].item(), box[1].item(), box[2].item(), box[3].item()
                x = int((x - 0.5 * w) * x_factor)
                y = int((y - 0.5 * h) * y_factor)
                w = int(w * x_factor)
                h = int(h * y_factor)
                box_coords = np.array([x, y, w, h])
                boxes.append(box_coords)

        # 应用NMS
        indexes = cv2.dnn.NMSBoxes(boxes, scores, 0.25, 0.45)

        result_boxes = []

        # 处理检测结果
        if len(indexes) > 0:
            # 处理NMSBoxes返回值的不同格式
            if hasattr(indexes, 'flatten'):
                indexes = indexes.flatten()
            elif isinstance(indexes, tuple):
                indexes = indexes[0] if indexes else []

            for i in indexes:
                if i < len(classifys):  # 确保索引有效
                    classify = classifys[i]
                    score = scores[i]
                    box = boxes[i]

                    print(f"检测到: {classify}, 置信度: {score:.2f}, 位置: {box}")

                    # 绘制检测结果
                    x, y, w, h = box[0], box[1], box[2], box[3]
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
                    label = f'{classify}: {score:.2f}'
                    cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    result_boxes.append({
                        'classify': classify,
                        'score': score,
                        'bbox': box.tolist() if hasattr(box, 'tolist') else box
                    })

        # 显示结果（可选）
        if len(result_boxes) > 0:
            predict = cv2.resize(img, (1600, 900))
            cv2.imshow("YOLO Detection Result", predict)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("⚠ 未检测到任何目标")

        return result_boxes

    except Exception as e:
        print(f"✗ 识别过程中出错: {e}")
        return []


def get_model_status():
    """获取模型状态信息"""
    return {
        'loaded': model_loaded,
        'error': load_error,
        'model_path': onnx_model_path,
        'file_exists': os.path.exists(onnx_model_path) if onnx_model_path else False
    }


# 测试函数
def test_recognize():
    """测试识别函数"""
    print("=== YOLO模型测试 ===")

    # 检查模型状态
    status = get_model_status()
    print(f"模型路径: {status['model_path']}")
    print(f"文件存在: {status['file_exists']}")
    print(f"模型加载: {status['loaded']}")

    if status['error']:
        print(f"错误信息: {status['error']}")

    # 测试图像路径
    test_image = 'curve_m1/images/7.jpg'
    if not os.path.exists(test_image):
        # 尝试其他可能的路径
        test_image = '7.jpg'
        if not os.path.exists(test_image):
            print("⚠ 测试图像不存在，请提供有效的图像路径")
            return []

    print(f"测试图像: {test_image}")
    results = recognize(test_image, 0.3)
    print(f"检测到 {len(results)} 个目标")

    for i, result in enumerate(results):
        print(f"目标 {i + 1}: {result}")

    return results


if __name__ == '__main__':
    test_recognize()