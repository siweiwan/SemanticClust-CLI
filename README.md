# SemanticClust-CLI

文本语义聚类交互工具，支持向量计算、文本聚类、余弦相似度及结果查看/导出。

## 环境要求

- Python 3.12+
- uv

## 快速开始

```bash
# 安装依赖
uv sync

# 运行程序
uv run python main.py
```

## 使用流程

主菜单提供以下操作，可连续使用，按 `q` 退出：

### 步骤一：向量计算

1. 选择「向量计算」
2. 选择计算模式：
   - **全量计算**：每次从 Excel 读取全部文本，重新计算向量
   - **增量计算**：加载已有文件，追加新内容，自动继承模型配置
3. 配置 DashScope API Key（首次自动提示）
4. 全量模式需输入模型名称（默认 text-embedding-v4）和维度（默认 1024）
5. 输入 Excel 文件路径
6. 自动分批调用 API（每批 10 条，超长文本自动截断）
7. 生成向量文件 `.npy` 和元数据 `.csv`

### 步骤二：文本聚类

1. 选择「文本聚类」
2. 自动列出当前目录的 `.npy` 和 `.csv` 文件，选择对应的文件
3. 选择聚类算法（KMeans / DBSCAN）
4. 生成带分类结果的 Excel 文件

### 步骤三：余弦相似度

1. 选择「余弦相似度」
2. 自动列出当前目录的向量/元数据文件，**同前缀文件自动配对**（如 `xxx_vectors_*.npy` ↔ `xxx_meta_*.csv`），并标记上次使用的文件
3. 通过**统一序号选择器**独立选择两批文本（每批支持多种指令）：
   - `1-50, 60-120, 5`：按序号区间/单序号追加选择
   - `all`：一键全选；`rm 20-25`：从已选中移除
   - `list [页码]`：分页预览文本（回车翻页）；`search 关键词`：定位文本序号
   - `done`：完成选择
4. 两批有相同文本时自动提示是否排除自身对 (i==j)
5. 计算前选择是否保存，以及 **SQLite / Excel / CSV** 格式；超过 Excel 单表上限时默认推荐 SQLite
6. 按 256 × 256 配对分块计算，显示实时进度，终端展示**全局最相似 Top 10**（降序）；不保存时仅保留 Top 10，不创建结果文件
7. 保存方式均保留全部配对：
   - **SQLite（`.sqlite`）**：原文按 ID 单独保存，配对表只存两个 ID 和相似度；本地单文件，可再次查看、导出，无需数据库服务
   - **Excel**：全量长表 + 全局排名 `Rank`，超限时自动分页，每页最多 1,048,575 条数据；`Args` sheet 记录参数
   - **CSV**：全量长表 + 全局排名，参数保存在同名 `_Args.csv`；Excel 打开 CSV 仍有行数限制

### 查看/导出 SQLite 结果

1. 主菜单选择「查看/导出 SQLite 结果」
2. 输入已生成的 `.sqlite` 文件路径，预览全局 Top 10
3. 选择 Excel 或 CSV，输入要导出的前 N 名（默认 1000），或输入 `all` 导出全部
4. 导出结果按相似度降序排列；同分时按 `ID_A`、`ID_B` 升序排列，排名为连续序号

相似度在排序和保存前限制到 `[-1, 1]`，消除浮点舍入导致的微小超界（例如 `1.0000006`）。已有结果文件不会自动改写。

SQLite 文件包含 `Texts`（原文）、`Similarities`（全部配对）、`Args`（来源、选择范围、模型配置、数量等参数），以及兼容长表字段的 `Result` 视图。可使用支持 SQLite 的工具查询：

```sql
-- 前 100 个配对及全局排名
SELECT * FROM Result ORDER BY Rank LIMIT 100;

-- 查询指定文本的高相似度匹配（适合先筛选配对，再关联原文）
SELECT s.ID_A, a.Text AS Text_A, s.ID_B, b.Text AS Text_B, s.Similarity
FROM Similarities AS s
JOIN Texts AS a ON a.ID = s.ID_A
JOIN Texts AS b ON b.ID = s.ID_B
WHERE s.ID_A = 1 AND s.Similarity >= 0.8
ORDER BY s.Similarity DESC, s.ID_B;
```

相似度计算使用内存映射加载向量，不再创建完整配对矩阵、全量列表或 DataFrame。Excel/CSV 使用临时 SQLite 文件完成排序并流式导出，需要额外磁盘空间；SQLite 的索引建立和全局排名查询也需要时间。全量比较的计算量和结果条数仍随两批数量的乘积增长，SQLite 文件不保证比压缩后的 Excel 更小。相同原文但不同 ID 仍保留为不同文本，`(A, B)` 和 `(B, A)` 均保留，仅按选项排除自身对。

新结果使用唯一临时文件生成，完成后才发布最终文件；失败或 Ctrl+C 时清理临时结果，已有同名文件不会覆盖。本版优化针对余弦相似度，聚类导出流程保持原有行为。

## 验证

```bash
uv run python -m unittest discover -s tests -v
```

## 增量计算说明

增量计算用于避免重复计算：
- 自动加载已有的向量文件和元数据文件
- 自动继承模型配置（model_name, dimension）
- 新文本计算向量后追加到原有数据
- 保存为新文件，不覆盖原文件

适用于数据量较大、分批处理的场景。

## 打包 EXE

```bash
# Windows
./build.bat

# Linux/macOS
bash build.sh
```

## 示例文件

项目根目录提供了示例文件 `data-example.xlsx`，首次测试建议使用此文件。
