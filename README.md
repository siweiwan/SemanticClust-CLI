# SemanticClust-CLI

文本语义聚类交互工具（分两步执行）。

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

## 使用流程

程序分为两个步骤，可连续使用：

### 步骤一：向量计算

1. 选择「向量计算」
2. 配置 DashScope API Key（首次自动提示）
3. 输入模型名称（默认 text-embedding-v4）和维度（默认 1024）
4. 输入 Excel 文件路径
5. 自动分批调用 API（每批 10 条，超长文本自动截断）
6. 生成向量文件 `.npy` 和元数据 `.csv`

### 步骤二：文本聚类

1. 选择「文本聚类」
2. 加载向量文件和元数据文件
3. 选择聚类算法（KMeans / DBSCAN）
4. 生成带分类结果的 Excel 文件

按 `q` 或 `Ctrl+C` 退出程序。

## 打包 EXE

```bash
# Windows
./build.bat

# Linux/macOS
bash build.sh
```

## 示例文件

项目根目录提供了示例文件 `data-example.xlsx`，首次测试建议使用此文件。