import cv2
import numpy as np
import pywt
import matplotlib.pyplot as plt
import os


class DWTWatermark:
    def __init__(self, watermark_strength=0.1):
        self.watermark_strength = watermark_strength  # 水印嵌入强度

    def embed_watermark(self, host_img, watermark_img):
        """
        将水印图像嵌入到宿主图像中
        :param host_img: 宿主图像 (numpy数组)
        :param watermark_img: 水印图像 (numpy数组)
        :return: 含水印的图像
        """
        # 将图像转换为浮点数类型
        host_img = host_img.astype(np.float32)
        watermark_img = watermark_img.astype(np.float32)

        # 调整水印图像尺寸以匹配宿主图像
        watermark_img = cv2.resize(watermark_img, (host_img.shape[1], host_img.shape[0]))

        # 执行3级小波变换
        coeffs_host = pywt.wavedec2(host_img, 'haar', level=3)
        coeffs_wm = pywt.wavedec2(watermark_img, 'haar', level=3)

        # 在第三级细节子带中嵌入水印
        coeffs_host[1] = tuple(
            host_detail + self.watermark_strength * wm_detail
            for host_detail, wm_detail in zip(coeffs_host[1], coeffs_wm[1])
        )

        # 重建含水印的图像
        watermarked_img = pywt.waverec2(coeffs_host, 'haar')

        # 裁剪到0-255范围并转换为uint8
        watermarked_img = np.clip(watermarked_img, 0, 255).astype(np.uint8)

        return watermarked_img

    def extract_watermark(self, watermarked_img, original_img):
        """
        从含水印图像中提取水印
        :param watermarked_img: 含水印的图像
        :param original_img: 原始宿主图像
        :return: 提取的水印图像
        """
        # 将图像转换为浮点数类型
        watermarked_img = watermarked_img.astype(np.float32)
        original_img = original_img.astype(np.float32)

        # 对含水印图像和原始图像执行小波变换
        coeffs_wmed = pywt.wavedec2(watermarked_img, 'haar', level=3)
        coeffs_orig = pywt.wavedec2(original_img, 'haar', level=3)

        # 提取水印
        extracted_coeffs = tuple(
            (wmed_detail - orig_detail) / self.watermark_strength
            for wmed_detail, orig_detail in zip(coeffs_wmed[1], coeffs_orig[1])
        )

        # 创建新的小波系数结构
        coeffs_extracted = [coeffs_orig[0]]  # 近似系数使用原始图像的
        coeffs_extracted.extend([extracted_coeffs] + coeffs_orig[2:])

        # 重建提取的水印
        extracted_watermark = pywt.waverec2(coeffs_extracted, 'haar')

        # 后处理：归一化到0-255范围
        min_val = extracted_watermark.min()
        max_val = extracted_watermark.max()

        if max_val - min_val > 0:
            extracted_watermark = 255 * (extracted_watermark - min_val) / (max_val - min_val)
        else:
            extracted_watermark = np.zeros_like(extracted_watermark)

        extracted_watermark = np.clip(extracted_watermark, 0, 255).astype(np.uint8)

        return extracted_watermark

    def calculate_similarity(self, original_wm, extracted_wm):
        """
        计算原始水印与提取水印的相似度（归一化相关系数）
        """
        # 调整尺寸确保相同
        original_wm = cv2.resize(original_wm, (extracted_wm.shape[1], extracted_wm.shape[0]))

        # 转换为浮点数
        orig = original_wm.astype(np.float32)
        extr = extracted_wm.astype(np.float32)

        # 计算归一化相关系数
        numerator = np.sum(orig * extr)
        denominator = np.sqrt(np.sum(orig ** 2) * np.sum(extr ** 2))

        return numerator / denominator if denominator != 0 else 0


def create_test_images():
    """创建测试用的宿主图像和水印图像"""
    # 创建宿主图像 - 512x512的风景图
    host_img = np.zeros((512, 512), dtype=np.uint8)

    # 添加渐变背景
    for i in range(512):
        host_img[:, i] = int(200 * i / 512)

    # 添加圆形太阳
    cv2.circle(host_img, (400, 100), 50, 255, -1)

    # 添加山形
    points = np.array([[0, 400], [150, 300], [300, 400], [450, 250], [512, 400]])
    cv2.fillPoly(host_img, [points], 150)

    # 保存宿主图像
    cv2.imwrite('host_image.jpg', host_img)
    print("已创建宿主图像: host_image.jpg")

    # 创建水印图像 - 128x128的Logo
    wm_size = 128
    watermark = np.zeros((wm_size, wm_size), dtype=np.uint8)

    # 添加文字水印
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(watermark, 'WATER', (10, 50), font, 0.8, 200, 2, cv2.LINE_AA)
    cv2.putText(watermark, 'MARK', (25, 90), font, 0.8, 200, 2, cv2.LINE_AA)

    # 添加边框
    cv2.rectangle(watermark, (5, 5), (wm_size - 5, wm_size - 5), 180, 3)

    # 添加简单图案
    cv2.line(watermark, (20, 20), (40, 40), 220, 2)
    cv2.circle(watermark, (wm_size // 2, wm_size // 2), 30, 240, 2)

    # 保存水印图像
    cv2.imwrite('watermark.png', watermark)
    print("已创建水印图像: watermark.png")

    return host_img, watermark


def apply_attacks(img):
    """
    对图像应用各种攻击用于鲁棒性测试
    返回攻击后的图像和攻击名称列表
    """
    attacked_images = []
    attack_names = []

    # 1. 水平翻转
    flipped = cv2.flip(img, 1)
    attacked_images.append(flipped)
    attack_names.append("水平翻转")

    # 2. 平移 (向右下平移20像素)
    rows, cols = img.shape[:2]
    M = np.float32([[1, 0, 20], [0, 1, 20]])
    translated = cv2.warpAffine(img, M, (cols, rows))
    attacked_images.append(translated)
    attack_names.append("平移")

    # 3. 裁剪 (中心区域裁剪50%)
    h, w = img.shape[:2]
    cropped = img[h // 4:3 * h // 4, w // 4:3 * w // 4]
    attacked_images.append(cropped)
    attack_names.append("裁剪")

    # 4. 对比度调整
    gamma = 0.5
    contrast_adjusted = np.uint8(np.clip(np.power(img / 255.0, gamma) * 255, 0, 255))
    attacked_images.append(contrast_adjusted)
    attack_names.append("对比度调整")

    # 5. 亮度调整
    gamma = 1.5
    brightness_adjusted = np.uint8(np.clip(np.power(img / 255.0, gamma) * 255, 0, 255))
    attacked_images.append(brightness_adjusted)
    attack_names.append("亮度调整")

    # 6. 高斯噪声
    mean = 0
    var = 0.01
    sigma = var ** 0.5
    gaussian = np.random.normal(mean, sigma, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + gaussian * 255
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    attacked_images.append(noisy)
    attack_names.append("高斯噪声")

    # 7. JPEG压缩 (模拟)
    jpeg_quality = 30
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    _, jpeg_encoded = cv2.imencode('.jpg', img, encode_param)
    jpeg_compressed = cv2.imdecode(jpeg_encoded, cv2.IMREAD_COLOR)
    attacked_images.append(jpeg_compressed)
    attack_names.append("JPEG压缩")

    # 8. 旋转 (15度)
    rows, cols = img.shape[:2]  # 重新获取尺寸，因为裁剪可能改变了尺寸
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), 15, 1)
    rotated = cv2.warpAffine(img, M, (cols, rows))
    attacked_images.append(rotated)
    attack_names.append("旋转")

    return attacked_images, attack_names


def main():
    print("数字水印系统 - DWT水印测试")

    # 检查并创建测试图像
    if not os.path.exists('host_image.jpg') or not os.path.exists('watermark.png'):
        print("创建测试图像...")
        host_img, watermark_img = create_test_images()
    else:
        print("加载已有图像...")
        host_img = cv2.imread('host_image.jpg', cv2.IMREAD_GRAYSCALE)
        watermark_img = cv2.imread('watermark.png', cv2.IMREAD_GRAYSCALE)

    # 显示创建/加载的图像
    plt.figure(figsize=(10, 5))
    plt.subplot(121)
    plt.imshow(host_img, cmap='gray')
    plt.title('宿主图像')
    plt.axis('off')

    plt.subplot(122)
    plt.imshow(watermark_img, cmap='gray')
    plt.title('水印图像')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('input_images.jpg')
    plt.show()

    # 2. 初始化水印系统
    watermark_system = DWTWatermark(watermark_strength=0.15)

    # 3. 嵌入水印
    print("正在嵌入水印...")
    watermarked_img = watermark_system.embed_watermark(host_img, watermark_img)
    cv2.imwrite('watermarked_image.jpg', watermarked_img)

    # 显示嵌入结果
    plt.figure(figsize=(10, 5))
    plt.subplot(121)
    plt.imshow(host_img, cmap='gray')
    plt.title('原始宿主图像')
    plt.axis('off')

    plt.subplot(122)
    plt.imshow(watermarked_img, cmap='gray')
    plt.title('含水印的图像')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('watermarked_comparison.jpg')
    plt.show()

    # 4. 提取水印 (未受攻击)
    print("正在提取水印...")
    extracted_wm = watermark_system.extract_watermark(watermarked_img, host_img)
    cv2.imwrite('extracted_watermark.png', extracted_wm)

    # 显示提取结果
    plt.figure(figsize=(10, 5))
    plt.subplot(121)
    plt.imshow(watermark_img, cmap='gray')
    plt.title('原始水印')
    plt.axis('off')

    plt.subplot(122)
    plt.imshow(extracted_wm, cmap='gray')
    plt.title('提取的水印')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('watermark_comparison.jpg')
    plt.show()

    # 5. 计算原始提取的相似度
    original_similarity = watermark_system.calculate_similarity(watermark_img, extracted_wm)
    print(f"原始提取相似度: {original_similarity:.4f}")

    # 6. 应用各种攻击并测试鲁棒性
    print("进行鲁棒性测试...")
    attacked_images, attack_names = apply_attacks(watermarked_img)

    # 7. 对每个受攻击图像提取水印并计算相似度
    similarities = []
    plt.figure(figsize=(15, 10))

    for i, (attacked_img, attack_name) in enumerate(zip(attacked_images, attack_names)):
        # 提取水印
        extracted_attacked = watermark_system.extract_watermark(attacked_img, host_img)

        # 计算相似度
        sim = watermark_system.calculate_similarity(watermark_img, extracted_attacked)
        similarities.append(sim)

        # 保存结果
        cv2.imwrite(f'attacked_{i}_{attack_name}.jpg', attacked_img)
        cv2.imwrite(f'extracted_wm_after_{attack_name}.png', extracted_attacked)

        # 显示结果
        plt.subplot(3, 3, i + 1)
        plt.imshow(extracted_attacked, cmap='gray')
        plt.title(f"{attack_name}\n相似度: {sim:.4f}")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('robustness_test_results.jpg')
    plt.show()

    # 打印汇总结果
    print("\n鲁棒性测试结果:")
    for name, sim in zip(attack_names, similarities):
        print(f"{name}: {sim:.4f}")


if __name__ == "__main__":
    main()