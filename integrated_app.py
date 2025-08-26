#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成化图像搜索应用程序
Integrated Image Search Application

功能包括：
1. 图片特征提取和索引
2. 图搜图功能
3. 数据库管理
4. 系统状态查看
"""

import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple
import traceback

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import torch
    from transformers import AutoImageProcessor, AutoModel
    from PIL import Image
    import numpy as np
    from pymilvus import MilvusClient
    import matplotlib.pyplot as plt
    from tqdm import tqdm
except ImportError as e:
    print(f"❌ 缺少必要的依赖包: {e}")
    print("请运行: pip install -r requirements.txt")
    sys.exit(1)

from config import COLLECTION_NAME, DIMENSION, MILVUS_URI, MODEL_NAME, MODEL_WEIGHTS


class IntegratedImageSearchApp:
    """集成化图像搜索应用程序"""
    
    def __init__(self):
        self.model = None
        self.transform = None
        self.device = None
        self.milvus_client = None
        self.collection_name = COLLECTION_NAME
        self.id_to_path_mapping = {}
        
        # 默认目录
        self.demo_images_dir = Path("demo_images")
        self.test_images_dir = Path("test_images")
        self.results_dir = Path("results")
        
        # 创建必要的目录
        self.results_dir.mkdir(exist_ok=True)
        
    def initialize_system(self):
        """初始化系统组件"""
        print("🚀 初始化图像搜索系统...")
        
        # 1. 初始化设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 2. 加载DINOv2模型
        print("加载DINOv2模型...")
        
        self.processor = AutoImageProcessor.from_pretrained(MODEL_WEIGHTS)
        self.model = AutoModel.from_pretrained(MODEL_WEIGHTS)
        self.model.to(self.device)
        self.model.eval()
        print("✅ DINOv2模型加载成功")
        
        # 3. DINOv2不需要单独的transform，使用processor处理
        print("✅ 图像处理器配置完成")
        
        # 4. 连接Milvus
        try:
            self.milvus_client = MilvusClient(uri=MILVUS_URI)
            print("✅ Milvus连接成功")
        except Exception as e:
            print(f"❌ Milvus连接失败: {e}")
            return False
            
        print("🎉 系统初始化完成!")
        return True
    
    def extract_features(self, image_path: str) -> np.ndarray:
        """提取单张图片的特征向量"""
        try:
            image = Image.open(image_path).convert('RGB')
            
            # 使用DINOv2 processor处理图像
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # 获取CLS token的特征 (第一个token)
                features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                features = features.flatten()
                
            return features
        except Exception as e:
            print(f"❌ 提取特征失败 {image_path}: {e}")
            return None
    
    def get_image_files(self, directory: Path) -> List[Path]:
        """获取目录中的所有图片文件"""
        if not directory.exists():
            return []
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = []
        
        for file_path in directory.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in image_extensions:
                image_files.append(file_path)
        
        return sorted(image_files)
    
    def create_collection(self):
        """创建Milvus集合"""
        if not self.model or not self.milvus_client:
            print("❌ 请先初始化系统")
            return False
            
        try:
            # 删除已存在的集合
            if self.milvus_client.has_collection(self.collection_name):
                print(f"删除已存在的集合: {self.collection_name}")
                self.milvus_client.drop_collection(self.collection_name)
            
            # 创建新集合
            print(f"创建集合: {self.collection_name}")
            print(f"特征维度: {DIMENSION}")
            
            self.milvus_client.create_collection(
                collection_name=self.collection_name,
                dimension=DIMENSION,
                metric_type="L2",
                consistency_level="Strong"
            )
            
            print("✅ 集合创建成功")
            return True
            
        except Exception as e:
            print(f"❌ 创建集合失败: {e}")
            traceback.print_exc()
            return False
    
    def index_images(self, image_directory: str = None):
        """索引图片到Milvus"""
        if not self.model or not self.milvus_client:
            print("❌ 请先初始化系统")
            return False
        
        # 选择图片目录
        if image_directory is None:
            print("\n📁 请选择要索引的图片目录：")
            print("1. demo_images (演示图片)")
            print("2. test_images (测试图片)")
            print("3. 自定义目录")
            
            while True:
                try:
                    choice = input("请选择 (1-3): ").strip()
                    if choice == '1':
                        target_dir = self.demo_images_dir
                        break
                    elif choice == '2':
                        target_dir = self.test_images_dir
                        break
                    elif choice == '3':
                        custom_path = input("请输入自定义目录路径: ").strip()
                        target_dir = Path(custom_path)
                        break
                    else:
                        print("❌ 无效选择，请重新输入")
                except KeyboardInterrupt:
                    print("\n❌ 操作已取消")
                    return False
        else:
            target_dir = Path(image_directory)
        
        if not target_dir.exists():
            print(f"❌ 目录不存在: {target_dir}")
            return False
        
        # 获取图片文件
        image_files = self.get_image_files(target_dir)
        if not image_files:
            print(f"❌ 在目录 {target_dir} 中未找到图片文件")
            return False
        
        print(f"📸 找到 {len(image_files)} 张图片")
        
        # 确保集合存在
        if not self.milvus_client.has_collection(self.collection_name):
            print("集合不存在，正在创建...")
            if not self.create_collection():
                return False
        
        # 提取特征并插入
        data_to_insert = []
        self.id_to_path_mapping = {}
        
        print("🔄 提取特征并索引到Milvus...")
        
        for i, image_path in enumerate(tqdm(image_files, desc="处理图片")):
            try:
                # 提取特征
                features = self.extract_features(str(image_path))
                if features is None:
                    continue
                
                # 准备插入数据
                record_id = i + 1
                data_to_insert.append({
                    "id": record_id,
                    "vector": features.tolist()
                })
                
                # 保存ID到路径的映射
                self.id_to_path_mapping[record_id] = str(image_path)
                
            except Exception as e:
                print(f"❌ 处理图片失败 {image_path}: {e}")
                continue
        
        if not data_to_insert:
            print("❌ 没有成功处理的图片")
            return False
        
        # 插入到Milvus
        try:
            print(f"💾 插入 {len(data_to_insert)} 条记录到Milvus...")
            self.milvus_client.insert(
                collection_name=self.collection_name,
                data=data_to_insert
            )
            print("✅ 索引完成!")
            return True
            
        except Exception as e:
            print(f"❌ 插入数据失败: {e}")
            traceback.print_exc()
            return False
    
    def search_similar_images(self, query_image_path: str = None, top_k: int = 20):
        """搜索相似图片"""
        if not self.model or not self.milvus_client:
            print("❌ 请先初始化系统")
            return False
        
        # 选择查询图片
        if query_image_path is None:
            query_image_path = input("请输入查询图片路径: ").strip()
        
        # 询问用户是否要自定义返回数量
        try:
            custom_k = input(f"请输入要返回的相似图片数量 (默认{top_k}张，直接按回车使用默认值): ").strip()
            if custom_k:
                top_k = int(custom_k)
                if top_k <= 0:
                    print("❌ 数量必须大于0，使用默认值20")
                    top_k = 20
                elif top_k > 100:
                    print("❌ 数量不能超过100，使用最大值100")
                    top_k = 100
        except ValueError:
            print("❌ 输入无效，使用默认值20")
            top_k = 20
        
        query_path = Path(query_image_path)
        if not query_path.exists():
            print(f"❌ 图片文件不存在: {query_path}")
            return False
        
        # 检查集合是否存在
        if not self.milvus_client.has_collection(self.collection_name):
            print(f"❌ 集合 {self.collection_name} 不存在，请先索引图片")
            return False
        
        try:
            # 提取查询图片特征
            print("🔍 提取查询图片特征...")
            query_features = self.extract_features(str(query_path))
            if query_features is None:
                return False
            
            # 搜索相似图片
            print("🔎 搜索相似图片...")
            search_results = self.milvus_client.search(
                collection_name=self.collection_name,
                data=[query_features.tolist()],
                limit=top_k,
                output_fields=["id"]
            )
            
            if not search_results or not search_results[0]:
                print("❌ 未找到相似图片")
                return False
            
            # 处理搜索结果
            results = search_results[0]
            print(f"\n🎯 找到 {len(results)} 张相似图片:")
            print("\n" + "="*80)
            
            # 提取所有距离值用于归一化
            distances = [result['distance'] for result in results]
            min_distance = min(distances) if distances else 0
            max_distance = max(distances) if distances else 1
            
            # 避免除零错误
            distance_range = max_distance - min_distance
            if distance_range == 0:
                distance_range = 1
            
            similar_images = []
            for i, result in enumerate(results, 1):
                result_id = result['id']
                raw_distance = result['distance']
                image_path = self.id_to_path_mapping.get(result_id, "未知路径")
                
                # 计算归一化的相似度分数 (0-1范围，1表示最相似)
                normalized_similarity = 1.0 - ((raw_distance - min_distance) / distance_range)
                
                print(f"{i:2d}. 相似度: {normalized_similarity:6.1%} (原始距离: {raw_distance:8.4f}) | 路径: {image_path}")
                
                similar_images.append({
                    'rank': i,
                    'path': image_path,
                    'distance': raw_distance,
                    'similarity': normalized_similarity
                })
            
            print("="*80)
            
            # 可视化结果
            self.visualize_search_results(str(query_path), similar_images)
            
            return True
            
        except Exception as e:
            print(f"❌ 搜索失败: {e}")
            traceback.print_exc()
            return False
    
    def visualize_search_results(self, query_image_path: str, similar_images: List[dict]):
        """可视化搜索结果 - 显示所有找到的相似图片"""
        try:
            total_images = len(similar_images) + 1  # 包括查询图片
            
            # 动态计算布局 - 根据图片数量智能调整
            if total_images <= 4:
                rows, cols = 1, total_images
                figsize = (4 * cols, 4)
            elif total_images <= 8:
                rows, cols = 2, 4
                figsize = (16, 8)
            elif total_images <= 12:
                rows, cols = 3, 4
                figsize = (16, 12)
            elif total_images <= 20:
                rows, cols = 4, 5
                figsize = (20, 16)
            elif total_images <= 30:
                rows, cols = 5, 6
                figsize = (24, 20)
            else:
                # 对于更多的图片，使用更大的网格
                cols = min(8, int(np.ceil(np.sqrt(total_images))))
                rows = int(np.ceil(total_images / cols))
                figsize = (4 * cols, 4 * rows)
            
            # 确保有足够的子图位置
            total_subplots = rows * cols
            
            fig, axes = plt.subplots(rows, cols, figsize=figsize)
            
            # 处理单个子图的情况
            if total_subplots == 1:
                axes = [axes]
            elif rows == 1:
                axes = axes.reshape(1, -1)
            elif cols == 1:
                axes = axes.reshape(-1, 1)
            
            # 将axes展平为一维数组以便处理
            axes_flat = axes.flatten() if total_subplots > 1 else [axes]
            
            # 显示查询图片（放在第一个位置）
            query_img = Image.open(query_image_path)
            axes_flat[0].imshow(query_img)
            axes_flat[0].set_title("查询图片", fontsize=10, fontweight='bold', color='red', pad=10)
            axes_flat[0].axis('off')
            
            # 显示所有相似图片
            for i, result in enumerate(similar_images):
                ax_idx = i + 1
                if ax_idx < len(axes_flat):
                    if os.path.exists(result['path']):
                        try:
                            img = Image.open(result['path'])
                            axes_flat[ax_idx].imshow(img)
                            # 调整标题字体大小，避免重叠
                            title_fontsize = max(8, min(10, 120 // cols))
                            axes_flat[ax_idx].set_title(
                                f"第{result['rank']}名\n相似度: {result['similarity']:.1%}", 
                                fontsize=title_fontsize,
                                pad=5
                            )
                            axes_flat[ax_idx].axis('off')
                        except Exception as e:
                            axes_flat[ax_idx].text(0.5, 0.5, f'加载失败\n{str(e)[:20]}...', 
                                                 ha='center', va='center', fontsize=8)
                            axes_flat[ax_idx].set_title(f"第{result['rank']}名", fontsize=8)
                            axes_flat[ax_idx].axis('off')
                    else:
                        axes_flat[ax_idx].text(0.5, 0.5, '图片不存在', ha='center', va='center', fontsize=8)
                        axes_flat[ax_idx].set_title(f"第{result['rank']}名", fontsize=8)
                        axes_flat[ax_idx].axis('off')
            
            # 隐藏多余的子图
            for i in range(total_images, len(axes_flat)):
                axes_flat[i].axis('off')
            
            # 调整布局，避免重叠
            plt.tight_layout(pad=2.0)
            
            # 保存结果
            output_path = self.results_dir / f"search_results_{int(time.time())}.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"📊 搜索结果已保存到: {output_path}")
            print(f"🖼️  已可视化显示查询图片 + {len(similar_images)}张相似图片")
            
            plt.show()
            
        except Exception as e:
            print(f"❌ 可视化失败: {e}")
            traceback.print_exc()
    
    def show_system_status(self):
        """显示系统状态"""
        print("\n📊 系统状态:")
        print("=" * 50)
        
        # 模型信息
        if self.model:
            print(f"模型状态: DINOv2 已加载")
            print(f"特征维度: {DIMENSION}")
            print(f"计算设备: {self.device}")
        else:
            print("模型状态: 未初始化")
        
        # Milvus状态
        if self.milvus_client:
            try:
                if self.milvus_client.has_collection(self.collection_name):
                    # 获取集合统计信息
                    count = len(self.milvus_client.query(
                        collection_name=self.collection_name,
                        filter="id >= 0",
                        output_fields=["id"],
                        limit=16384
                    ))
                    print(f"Milvus状态: 已连接")
                    print(f"集合名称: {self.collection_name}")
                    print(f"索引图片数量: {count}")
                else:
                    print(f"Milvus状态: 已连接，但集合 {self.collection_name} 不存在")
            except Exception as e:
                print(f"Milvus状态: 连接异常 - {e}")
        else:
            print("Milvus状态: 未连接")
        
        # 目录状态
        print(f"\n📁 目录状态:")
        demo_count = len(self.get_image_files(self.demo_images_dir))
        test_count = len(self.get_image_files(self.test_images_dir))
        print(f"演示图片目录: {demo_count} 张图片")
        print(f"测试图片目录: {test_count} 张图片")
        
        print("=" * 50)
    
    def cleanup(self):
        """清理资源"""
        if self.milvus_client:
            try:
                # Milvus客户端会自动清理
                pass
            except:
                pass
    
    def run(self):
        """运行主程序"""
        print("🎨 集成化图像搜索系统")
        print("=" * 50)
        
        while True:
            try:
                print("\n📋 主菜单:")
                print("1. 初始化系统")
                print("2. 创建/重置集合")
                print("3. 索引图片")
                print("4. 搜索相似图片")
                print("5. 查看系统状态")
                print("0. 退出程序")
                
                choice = input("\n请选择操作 (0-5): ").strip()
                
                if choice == '0':
                    print("👋 再见!")
                    break
                elif choice == '1':
                    self.initialize_system()
                elif choice == '2':
                    self.create_collection()
                elif choice == '3':
                    self.index_images()
                elif choice == '4':
                    self.search_similar_images()
                elif choice == '5':
                    self.show_system_status()
                else:
                    print("❌ 无效选择，请重新输入")
                    
            except KeyboardInterrupt:
                print("\n\n👋 程序已退出")
                break
            except Exception as e:
                print(f"❌ 发生错误: {e}")
                traceback.print_exc()
        
        # 清理资源
        self.cleanup()


def main():
    """主函数"""
    app = IntegratedImageSearchApp()
    app.run()


if __name__ == "__main__":
    main()