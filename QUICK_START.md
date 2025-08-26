# 🚀 快速开始指南

## 一键运行演示

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行演示
python demo.py
```

就这么简单！演示将会：
- ✅ 自动连接到Milvus Lite数据库
- ✅ 加载19张演示图像并提取特征
- ✅ 索引到Milvus向量数据库
- ✅ 使用3张查询图像进行搜索
- ✅ 生成可视化结果 (`search_results.png`)

## 使用您的图像

```bash
# 1. 替换演示图像
cp /path/to/your/images/* demo_images/

# 2. 替换查询图像  
cp /path/to/your/queries/* test_images/

# 3. 运行演示
python demo.py
```

## 演示结果

运行成功后您将看到：
- 📊 **控制台输出**: 详细的处理和搜索结果
- 🖼️ **可视化图片**: `search_results.png` 
- 💾 **数据库文件**: `milvus_demo.db` (可重复使用)

## 技术特点

- **深度学习特征**: ResNet50提取2048维向量
- **向量数据库**: Milvus Lite持久化存储
- **搜索算法**: L2距离相似性搜索
- **可视化**: 自动生成搜索结果对比图

## 系统要求

- Python 3.10+
- 约1GB可用内存
- 约200MB磁盘空间

## 下一步

- 📖 查看 `README.md` 了解详细功能
- 🔧 查看 `config.py` 调整参数
- 💻 查看 `example_usage.py` 学习API使用


