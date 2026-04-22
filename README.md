# SemanticClust-CLI

文本语义聚类交互工具。

## 环境要求

- Python 3.10+
- uv

## 快速开始

```bash
# 安装依赖
uv sync

# 运行程序
uv run python main.py
```

## 打包 EXE

```bash
# Windows
./build.bat

# Linux/macOS
bash build.sh
```

## 示例文件

项目根目录提供了示例文件 `data-example.xlsx`
首次测试建议使用此文件。

## 功能说明

1. 配置 DashScope API Key（首次会自动提示输入）
2. 选择 embedding 模型和维度
3. 输入待处理的 Excel 文件路径
4. 选择聚类算法（KMeans / DBSCAN）
5. 自动生成带分类结果的 Excel 文件