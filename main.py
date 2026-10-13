import questionary
import pandas as pd
import numpy as np
import dashscope
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import normalize
import sys
import os
import tempfile
from contextlib import closing
from datetime import datetime
from dotenv import load_dotenv, set_key
from similarity_storage import (
    MAX_EXCEL_ROWS, compute_similarity, export_results,
    iter_ranked_results, open_result_database, result_count,
)

# 配置文件路径
CONFIG_FILE = ".env"


def enable_ansi():
    """Windows 控制台启用 ANSI 颜色 (VT 模式)，非 Windows 环境自动忽略"""
    if os.name == 'nt' and sys.stdout.isatty():
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleMode(
                ctypes.windll.kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass


enable_ansi()

# 批次配色：第一批绿色，第二批黄色；非终端环境 (管道/重定向) 自动降级为无色
if sys.stdout.isatty():
    C_BATCH_A = '\x1b[32m'  # 绿
    C_BATCH_B = '\x1b[33m'  # 黄
    C_RESET = '\x1b[0m'
else:
    C_BATCH_A = C_BATCH_B = C_RESET = ''


def load_or_ask_api_key():
    """加载持久化的 API Key 或引导用户输入"""
    load_dotenv(CONFIG_FILE)
    saved_key = os.getenv("DASHSCOPE_API_KEY")

    if saved_key:
        print(f"✅ 已自动加载持久化的 API Key: {saved_key[:4]}{'*' * 8}{saved_key[-4:]}")
        return saved_key

    # 没有找到保存的 key，提示输入
    api_key = questionary.password("未发现保存的 Key，请输入您的 API Key:").ask()
    if not api_key:
        print("❌ API Key 不能为空")
        sys.exit(1)

    # 询问是否持久化
    should_save = questionary.confirm("是否需要持久化此 API Key 以便下次直接使用？", default=True).ask()
    if should_save:
        set_key(CONFIG_FILE, "DASHSCOPE_API_KEY", api_key)
        print(f"💾 API Key 已保存至 {os.path.abspath(CONFIG_FILE)}")

    return api_key


def get_embeddings(texts, api_key, model_name, dimension, batch_size=10, max_tokens=8192):
    """分批次获取文本向量，支持批量处理和 Token 限制"""
    import tiktoken
    dashscope.api_key = api_key

    # 初始化 tokenizer（用于计算 Token 数，使用 cl100k_base 编码器）
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:
        encoding = None  # 如果失败则跳过 Token 截断

    # 截断超长文本
    def truncate_text(text, max_tokens):
        if encoding is None:
            return text
        tokens = encoding.encode(text)
        if len(tokens) > max_tokens:
            return encoding.decode(tokens[:max_tokens])
        return text

    # 分批处理
    all_embeddings = []
    total = len(texts)

    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        # 截断每条文本
        batch = [truncate_text(t, max_tokens) for t in batch]

        # 进度条
        progress = min(i + batch_size, total)
        bar_len = 30
        filled = int(bar_len * progress / total)
        bar = '█' * filled + '░' * (bar_len - filled)
        print(f"\r  [{bar}] {progress}/{total}", end='', flush=True)

        try:
            resp = dashscope.TextEmbedding.call(
                model=model_name,
                input=batch,
                dimension=dimension
            )
            if resp.status_code != 200:
                raise Exception(resp.message)
            all_embeddings.extend([item['embedding'] for item in resp.output['embeddings']])
        except Exception as e:
            print(f"\n❌ API 调用失败: {e}")
            if "Authentication" in str(e):
                print(f"💡 提示：如果 API Key 填写错误，请手动修改或删除 {CONFIG_FILE} 文件。")
            sys.exit(1)

    return np.array(all_embeddings)


def is_float(value):
    try:
        float(value)
        return True
    except:
        return False


def step_embed():
    """步骤一：向量计算"""
    print(f"\n{'='*10} 向量计算 {'='*10}\n")

    # --- 1. 选择计算模式 ---
    embed_mode = questionary.select(
        "请选择向量计算模式:",
        choices=[
            questionary.Choice("1. 全量计算", value="full"),
            questionary.Choice("2. 增量计算（追加到已有文件）", value="incremental"),
        ]
    ).ask()

    api_key = load_or_ask_api_key()

    if embed_mode == "incremental":
        # --- 增量计算 ---
        print("\n--- 增量计算模式 ---")

        # 加载已有文件
        npy_files = [f for f in os.listdir('.') if f.endswith('.npy')]
        if not npy_files:
            print("❌ 当前目录没有找到 .npy 文件"); return

        existing_vectors_file = questionary.select(
            "请选择已有的向量文件 (.npy):",
            choices=npy_files
        ).ask()

        csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
        if not csv_files:
            print("❌ 当前目录没有找到 .csv 文件"); return

        existing_meta_file = questionary.select(
            "请选择已有的元数据文件 (.csv):",
            choices=csv_files
        ).ask()

        try:
            existing_vectors = np.load(existing_vectors_file)
            existing_meta = pd.read_csv(existing_meta_file, encoding='utf-8')
        except Exception as e:
            print(f"❌ 加载失败: {e}"); return

        # 自动继承配置（兼容旧格式文件）
        if 'model_name' in existing_meta.columns and 'dimension' in existing_meta.columns:
            model_name = existing_meta['model_name'].iloc[0]
            dimension = int(existing_meta['dimension'].iloc[0])
            print(f"✅ 已继承配置: model={model_name}, dimension={dimension}")
        else:
            print("⚠️  元数据文件不包含模型配置信息，请重新输入:")
            model_name = questionary.text("  模型名称:", default="text-embedding-v4").ask()
            dim_str = questionary.text("  维度 (dimension):", default="1024").ask()
            dimension = int(dim_str) if dim_str.isdigit() else 1024

        # 读取新数据
        input_file = questionary.path("请输入新增的 Excel 文件路径:").ask()
        if not input_file or not os.path.exists(input_file):
            print("❌ 文件不存在"); return

        try:
            df = pd.read_excel(input_file, usecols=[0]).dropna()
            new_texts = df.iloc[:, 0].astype(str).tolist()
        except Exception as e:
            print(f"❌ 读取失败: {e}"); return

        if not new_texts:
            print("❌ 文件中没有有效文本"); return

        print(f"\n📡 正在获取新向量 (共 {len(new_texts)} 条)...")
        new_embeddings = get_embeddings(new_texts, api_key, model_name, dimension)
        new_embeddings = normalize(new_embeddings).astype('float32')

        # 追加合并
        all_embeddings = np.vstack([existing_vectors, new_embeddings])
        all_texts = existing_meta['text'].tolist() + new_texts

        # 保存到新文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        vectors_file = f"{base_name}_vectors_{timestamp}.npy"
        meta_file = f"{base_name}_meta_{timestamp}.csv"

        try:
            np.save(vectors_file, all_embeddings)
            pd.DataFrame({
                "text": all_texts,
                "model_name": [model_name] * len(all_texts),
                "dimension": [dimension] * len(all_texts)
            }).to_csv(meta_file, index=False, encoding='utf-8')

            print("\n" + "✨"*15)
            print(f"✅ 增量计算完成！")
            print(f"📊 新增 {len(new_texts)} 条，总计 {len(all_texts)} 条")
            print(f"📂 向量文件: {os.path.abspath(vectors_file)}")
            print(f"📂 元数据文件: {os.path.abspath(meta_file)}")
            print("✨"*15)
        except Exception as e:
            print(f"❌ 保存失败: {e}")

    else:
        # --- 全量计算 ---
        print("\n--- 全量计算模式 ---")

        model_name = questionary.text("2. 请输入模型名称:", default="text-embedding-v4").ask()
        dim_str = questionary.text("3. 请输入维度 (dimension):", default="1024").ask()
        dimension = int(dim_str) if dim_str.isdigit() else 1024

        input_file = questionary.path("4. 请输入或拖入 Excel 文件路径:").ask()
        if not input_file or not os.path.exists(input_file):
            print("❌ 文件不存在"); return

        print("\n⏳ 正在读取 Excel 数据...")
        try:
            df = pd.read_excel(input_file, usecols=[0]).dropna()
            texts = df.iloc[:, 0].astype(str).tolist()
        except Exception as e:
            print(f"❌ 读取失败: {e}"); return

        if not texts:
            print("❌ 文件中没有有效文本"); return

        print(f"📡 正在获取向量 (共 {len(texts)} 条)...")
        embeddings = get_embeddings(texts, api_key, model_name, dimension)
        embeddings = normalize(embeddings).astype('float32')

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        vectors_file = f"{base_name}_vectors_{timestamp}.npy"
        meta_file = f"{base_name}_meta_{timestamp}.csv"

        try:
            np.save(vectors_file, embeddings)
            pd.DataFrame({
                "text": texts,
                "model_name": [model_name] * len(texts),
                "dimension": [dimension] * len(texts)
            }).to_csv(meta_file, index=False, encoding='utf-8')

            print("\n" + "✨"*15)
            print(f"✅ 向量计算完成！")
            print(f"📂 向量文件: {os.path.abspath(vectors_file)}")
            print(f"📂 元数据文件: {os.path.abspath(meta_file)}")
            print("✨"*15)
        except Exception as e:
            print(f"❌ 保存失败: {e}")


def step_cluster():
    """步骤二：文本聚类"""
    print(f"\n{'='*10} 文本聚类 {'='*10}\n")

    # --- 1. 加载向量文件 ---
    npy_files = [f for f in os.listdir('.') if f.endswith('.npy')]
    if not npy_files:
        print("❌ 当前目录没有找到 .npy 文件"); return

    vectors_file = questionary.select(
        "1. 选择向量文件 (.npy):",
        choices=npy_files
    ).ask()

    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    if not csv_files:
        print("❌ 当前目录没有找到 .csv 文件"); return

    meta_file = questionary.select(
        "2. 选择元数据文件 (.csv):",
        choices=csv_files
    ).ask()

    try:
        embeddings = np.load(vectors_file)
        meta_df = pd.read_csv(meta_file, encoding='utf-8')
        texts = meta_df['text'].astype(str).tolist()
    except Exception as e:
        print(f"❌ 加载失败: {e}"); return

    if len(texts) != len(embeddings):
        print("❌ 向量数量与文本数量不匹配"); return

    print(f"📊 已加载 {len(texts)} 条数据")

    # --- 3. 算法配置 ---
    algo = questionary.select(
        "3. 请选择聚类算法:",
        choices=[
            questionary.Choice("KMeans (指定分组数量)", value="kmeans"),
            questionary.Choice("DBSCAN (自动发现分组)", value="dbscan"),
        ]
    ).ask()

    final_params = {"algorithm": algo}

    if algo == "kmeans":
        n_str = questionary.text("请输入分组数量 (n_clusters):",
                                default="3",
                                validate=lambda text: text.isdigit() or "请输入整数").ask()
        final_params['n_clusters'] = int(n_str)
    else:
        eps_choice = questionary.select(
            "请选择/设置 eps (距离阈值):",
            choices=[
                questionary.Choice("标准 (0.15)", value="0.15"),
                questionary.Choice("宽松 (0.3)", value="0.3"),
                questionary.Choice("严格 (0.05)", value="0.05"),
                questionary.Choice("自定义输入", value="custom"),
            ]
        ).ask()

        if eps_choice == "custom":
            eps_val = questionary.text("请输入自定义 eps 值 (0.01 到 1.0 之间):",
                                      default="0.3",
                                      validate=lambda text: is_float(text) or "请输入有效的数字").ask()
            final_params['eps'] = float(eps_val)
        else:
            final_params['eps'] = float(eps_choice)

    # --- 4. 执行聚类 ---
    print(f"\n⏳ 正在进行 {algo} 聚类计算...")
    if algo == 'kmeans':
        model = KMeans(n_clusters=final_params['n_clusters'], random_state=0, n_init='auto')
    else:
        model = DBSCAN(eps=final_params['eps'], min_samples=2, metric='cosine')

    labels = model.fit_predict(embeddings)

    # --- 5. 输出结果 ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"ClustResult_{timestamp}.xlsx"

    result_df = pd.DataFrame({"text": texts, "类别ID": labels})
    result_df = result_df.sort_values(by='类别ID')

    args_df = pd.DataFrame(list(final_params.items()), columns=['Parameter', 'Value'])
    args_df.loc[len(args_df)] = ["ProcessTime", timestamp]

    try:
        with pd.ExcelWriter(output_filename, engine='openpyxl') as writer:
            result_df.to_excel(writer, sheet_name='Result', index=False)
            args_df.to_excel(writer, sheet_name='Args', index=False)

        print("\n" + "✨"*15)
        print(f"✅ 聚类完成！")
        print(f"📂 路径: {os.path.abspath(output_filename)}")
        print("✨"*15)
    except Exception as e:
        print(f"❌ 保存失败: {e}")


def parse_range_input(text):
    """解析 '1-50, 60-120, 5' 为 1-based 序号集合，支持中文逗号"""
    indices = set()
    for part in text.replace('，', ',').split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            try:
                start, end = part.split('-', 1)
                start, end = int(start), int(end)
                if start > end:
                    start, end = end, start
                indices.update(range(start, end + 1))
            except ValueError:
                continue
        else:
            try:
                indices.add(int(part))
            except ValueError:
                continue
    return indices


def format_selection(indices):
    """将序号集合压缩为区间摘要，如 {1,2,3,5} -> '1-3, 5'"""
    if not indices:
        return "(空)"
    sorted_idx = sorted(indices)
    ranges = []
    start = prev = sorted_idx[0]
    for n in sorted_idx[1:]:
        if n == prev + 1:
            prev = n
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = n
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(ranges)


def file_stem(filename):
    """提取文件配对前缀: xxx_vectors_时间戳.npy / xxx_meta_时间戳.csv -> xxx"""
    name = os.path.splitext(os.path.basename(filename))[0]
    for marker in ('_vectors_', '_meta_'):
        if marker in name:
            return name.split(marker)[0]
    return name


def select_paired_files():
    """选择向量与元数据文件：按前缀自动配对，记忆上次选择"""
    npy_files = [f for f in os.listdir('.') if f.endswith('.npy')]
    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    if not npy_files or not csv_files:
        print("❌ 当前目录缺少 .npy 或 .csv 文件"); return None

    last_vec = os.getenv('LAST_SIM_VECTORS')
    last_meta = os.getenv('LAST_SIM_META')

    csv_by_stem = {file_stem(f): f for f in csv_files}

    # 向量文件选项：优先展示已配对组合，标记上次使用
    choices = []
    for npy in sorted(npy_files):
        stem = file_stem(npy)
        csv = csv_by_stem.get(stem)
        label = f"{npy} (→ {csv})" if csv else f"{npy} (未配对)"
        if npy == last_vec:
            label += " ← 上次使用"
        choices.append(questionary.Choice(label, value=(npy, csv)))

    selection = questionary.select("1. 选择向量文件 (.npy):", choices=choices).ask()
    if selection is None:
        return None
    vectors_file, meta_file = selection

    # 未配对则手动选择元数据文件，上次使用排最前
    if meta_file is None:
        csv_choices = []
        for csv in sorted(csv_files):
            label = f"{csv} ← 上次使用" if csv == last_meta else csv
            csv_choices.append(questionary.Choice(label, value=csv))
        meta_file = questionary.select("2. 选择元数据文件 (.csv):", choices=csv_choices).ask()
        if meta_file is None:
            return None

    return vectors_file, meta_file


def unified_selector(title, texts, color=''):
    """统一序号选择器：指令循环选择文本序号 (1-based)，color 为批次高亮色"""
    total = len(texts)
    page_size = 20
    selected = set()
    page = 1
    pages = (total + page_size - 1) // page_size

    def show_page(p):
        start = (p - 1) * page_size
        items = texts[start:start + page_size]
        if not items:
            print("  (没有更多内容)")
            return
        if pages > 1:
            end = min(start + page_size, total)
            print(f"  —— 第 {p}/{pages} 页 (序号 {start + 1}-{end}) ——")
        for i, text in enumerate(items, start=start + 1):
            mark = f"{color} ✓{C_RESET}" if i in selected else ""
            display = text[:57] + "…" if len(text) > 58 else text
            print(f"  {color}[{i:>5}]{C_RESET} {display}{mark}")

    print(f"\n{color}—— {title} ——{C_RESET} 共 {total} 条")
    show_page(page)

    while True:
        cmd = questionary.text(
            "指令 (1-50 选 / all 全选 / rm 排除 / list 翻页 / search 定位 / done 完成 / help):"
        ).ask()
        if cmd is None:
            return None
        cmd = cmd.strip().lower()

        if not cmd:
            page = page % pages + 1
            show_page(page)
            continue

        if cmd in ('help', '?'):
            print("  📖 指令说明:")
            print("     1-50, 60-120, 5   追加选择 (区间/单序号混合)")
            print("     all               全选全部文本")
            print("     rm 20-25          从已选中排除")
            print("     list [页码]       翻页预览 (直接回车 = 下一页)")
            print("     search 关键词     定位匹配文本的序号")
            print("     clear             清空已选")
            print("     done              完成本批选择")
            continue

        if cmd == 'all':
            selected = set(range(1, total + 1))
            print(f"  {color}✔ 已选 {len(selected)} 条: {format_selection(selected)}{C_RESET}")
            continue

        if cmd == 'clear':
            selected.clear()
            print(f"  {color}✔ 已清空{C_RESET}")
            continue

        if cmd == 'done':
            if not selected:
                print("  ⚠ 请先选择至少一条文本")
                continue
            print(f"  {color}✔ 完成，共 {len(selected)} 条: {format_selection(selected)}{C_RESET}")
            break

        if cmd == 'rm':
            print("  💡 用法: rm 20-25")
            continue

        if cmd.startswith('rm '):
            removed = parse_range_input(cmd[3:])
            before = len(selected)
            selected -= removed
            removed_n = before - len(selected)
            suffix = f" (移除 {removed_n} 条)" if removed_n else ""
            print(f"  {color}✔ 已选 {len(selected)} 条: {format_selection(selected)}{C_RESET}{suffix}")
            continue

        if cmd.startswith('list'):
            parts = cmd.split()
            if len(parts) > 1 and parts[1].isdigit():
                page = max(1, min(int(parts[1]), pages))
            else:
                page = page % pages + 1
            show_page(page)
            continue

        if cmd.startswith('search '):
            keyword = cmd[7:].strip()
            matches = [i for i, t in enumerate(texts, 1) if keyword in t.lower()]
            if not matches:
                print(f"  ⚠ 没有匹配 '{keyword}'")
                continue
            for n in matches[:30]:
                text = texts[n - 1]
                mark = f"{color} ✓{C_RESET}" if n in selected else ""
                display = text[:57] + "…" if len(text) > 58 else text
                print(f"  {color}[{n:>5}]{C_RESET} {display}{mark}")
            if len(matches) > 30:
                print(f"  … 共 {len(matches)} 条匹配，仅显示前 30 条")
            continue

        indices = parse_range_input(cmd)
        if indices:
            out_of_range = {n for n in indices if not 1 <= n <= total}
            indices -= out_of_range
            if out_of_range:
                print(f"  ⚠ 忽略越界序号: {format_selection(out_of_range)} (有效 1-{total})")
            before = len(selected)
            selected |= indices
            print(f"  {color}✔ 已选 {len(selected)} 条: {format_selection(selected)}{C_RESET}")
            continue

        print("  ❓ 无法识别的指令，输入 help 查看说明")

    return list(sorted(selected))


def show_progress(done, total):
    filled = int(30 * done / total) if total else 30
    bar = '█' * filled + '░' * (30 - filled)
    print(f"\r  [{bar}] {done:,}/{total:,} 对", end='', flush=True)


def select_result_format(total):
    large = total > MAX_EXCEL_ROWS
    if large:
        pages = (total + MAX_EXCEL_ROWS - 1) // MAX_EXCEL_ROWS
        print(f"ℹ️ 超过 Excel 单表上限，Excel 全量保存需 {pages} 页；推荐 SQLite。")
    return questionary.select(
        "选择保存格式（均全量保留）:",
        choices=[
            questionary.Choice("SQLite —— 本地单文件，可查询、筛选和再次导出", value='sqlite'),
            questionary.Choice("Excel —— 可直接查看；大量结果时文件大、写入慢", value='xlsx'),
            questionary.Choice("CSV —— 便于交换；Excel 打开仍有行数限制", value='csv'),
        ],
        default='sqlite' if large else 'xlsx',
    ).ask()


def step_similarity():
    """步骤三：余弦相似度"""
    print(f"\n{'='*10} 余弦相似度 {'='*10}\n")

    # --- 1. 选择向量与元数据文件（自动配对 + 记忆） ---
    files = select_paired_files()
    if files is None:
        return
    vectors_file, meta_file = files

    try:
        embeddings = np.load(vectors_file, mmap_mode='r')
        meta_df = pd.read_csv(meta_file, encoding='utf-8')
        texts = meta_df['text'].astype(str).tolist()
    except Exception as e:
        print(f"❌ 加载失败: {e}"); return

    if embeddings.ndim != 2 or len(texts) != len(embeddings):
        print("❌ 向量数量与文本数量不匹配"); return
    if not texts:
        print("❌ 文件中没有有效文本"); return

    # 记忆本次选择，供下次启动默认
    set_key(CONFIG_FILE, "LAST_SIM_VECTORS", vectors_file)
    set_key(CONFIG_FILE, "LAST_SIM_META", meta_file)

    print(f"📊 已加载 {len(texts)} 条数据")

    # --- 2. 选择两批文本 ---
    selected_a = unified_selector("第一批文本", texts, color=C_BATCH_A)
    if selected_a is None:
        return

    selected_b = unified_selector("第二批文本", texts, color=C_BATCH_B)
    if selected_b is None:
        return

    # --- 3. 自相似排除 ---
    overlap = set(selected_a) & set(selected_b)
    exclude_self = False
    if overlap:
        exclude_self = questionary.confirm(
            f"两批有 {len(overlap)} 条相同文本，是否排除自身对 (i==j)?",
            default=True
        ).ask()
        if exclude_self is None:
            return

    # --- 4. 计算前确定存储方式，避免全量结果驻留内存 ---
    expected_pairs = len(selected_a) * len(selected_b) - (len(overlap) if exclude_self else 0)
    if not expected_pairs:
        print("❌ 排除自身对后没有可展示的结果"); return
    print(f"\n📊 预计产生 {expected_pairs:,} 个相似度对")
    should_save = questionary.confirm("是否保存全量结果到文件?", default=True).ask()
    if should_save is None:
        return
    mode = select_result_format(expected_pairs) if should_save else None
    if should_save and mode is None:
        return
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args = {
        'VectorsFile': os.path.abspath(vectors_file),
        'MetaFile': os.path.abspath(meta_file),
        'Selection_A': format_selection(selected_a),
        'Selection_B': format_selection(selected_b),
        'ProcessTime': timestamp,
    }
    for column in ('model_name', 'dimension'):
        if column in meta_df.columns and not meta_df.empty:
            args[column] = meta_df[column].iloc[0]
    print(f"\n⏳ 正在分块计算 {len(selected_a)} × {len(selected_b)} 相似度...")
    save_path = None
    try:
        if mode is None:
            summary = compute_similarity(
                embeddings, texts, selected_a, selected_b, exclude_self,
                progress=show_progress,
            )
        elif mode == 'sqlite':
            save_path = f"SimilarityResult_{timestamp}.sqlite"
            summary = compute_similarity(
                embeddings, texts, selected_a, selected_b, exclude_self,
                database_file=save_path, args=args, progress=show_progress,
            )
        else:
            # Excel/CSV 也通过磁盘中间结果排序，不再创建全量 DataFrame。
            with tempfile.TemporaryDirectory(prefix='.similarity-', dir='.') as directory:
                database_file = os.path.join(directory, 'results.sqlite')
                summary = compute_similarity(
                    embeddings, texts, selected_a, selected_b, exclude_self,
                    database_file=database_file, args=args, progress=show_progress,
                )
                print('\n⏳ 正在按全局排名导出...')
                save_path = export_results(
                    database_file, f"SimilarityResult_{timestamp}.{mode}",
                    progress=show_progress,
                )
    except Exception as e:
        print(f"\n❌ 计算或保存失败: {e}")
        input("\n按回车键返回主菜单...")
        return

    # --- 5. 预览全局 Top 10 ---
    print("\n" + "=" * 90)
    print("全局最相似 Top 10 (相似度降序):")
    for rank, (idx_a, idx_b, sim) in enumerate(summary.top_pairs, 1):
        text_a, text_b = texts[idx_a - 1], texts[idx_b - 1]
        ta = text_a[:26] + "…" if len(text_a) > 27 else text_a
        tb = text_b[:26] + "…" if len(text_b) > 27 else text_b
        print(f"  #{rank:<3} {sim:.4f}  [{idx_a}]{ta} → [{idx_b}]{tb}")
    print("=" * 90)
    print(f"共 {summary.count:,} 个相似度对" + (" (已排除自身对)" if exclude_self else ""))
    if save_path:
        print(f"✅ 已保存到: {os.path.abspath(save_path)}")
        if mode == 'sqlite':
            print('💡 主菜单「查看/导出 SQLite 结果」可预览和导出；数据库 Result 视图含全局 Rank。')
        input("\n按回车键返回主菜单...")


def step_result_export():
    """预览已有数据库的 Top 10，按需导出前 N 名或全部结果。"""
    database_file = questionary.path("请输入 SQLite 结果文件路径 (.sqlite/.db):").ask()
    if not database_file:
        return
    try:
        with closing(open_result_database(database_file)) as connection:
            total = result_count(connection)
            print(f"\n📊 共 {total:,} 个相似度对，全局 Top 10:")
            for idx_a, text_a, idx_b, text_b, score, rank in iter_ranked_results(connection, 10):
                print(f"  #{rank:<3} {score:.4f}  [{idx_a}]{text_a[:26]} → [{idx_b}]{text_b[:26]}")
        mode = questionary.select(
            "选择操作:",
            choices=[questionary.Choice('导出 Excel', value='xlsx'),
                     questionary.Choice('导出 CSV', value='csv'),
                     questionary.Choice('返回主菜单', value='back')],
        ).ask()
        if mode in (None, 'back'):
            return
        count_text = questionary.text(
            "导出前多少名？输入 all 导出全部:", default='1000',
            validate=lambda value: value.strip().lower() == 'all' or
            (value.strip().isdigit() and int(value.strip()) > 0) or '请输入正整数或 all',
        ).ask()
        if count_text is None:
            return
        limit = None if count_text.strip().lower() == 'all' else int(count_text.strip())
        export_total = total if limit is None else min(total, limit)
        if mode == 'xlsx' and export_total > MAX_EXCEL_ROWS:
            pages = (export_total + MAX_EXCEL_ROWS - 1) // MAX_EXCEL_ROWS
            print(f"ℹ️ 本次 Excel 全量导出将分 {pages} 页，文件可能较大。")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_file = f"SimilarityExport_{timestamp}.{mode}"
        save_path = export_results(database_file, output_file, limit, show_progress)
        print(f"\n✅ 已保存到: {save_path}")
        input("\n按回车键返回主菜单...")
    except Exception as e:
        print(f"\n❌ 查看或导出失败: {e}")
        input("\n按回车键返回主菜单...")


def main():
    print(f"\n{'='*10} 文本语义聚类交互工具 {'='*10}\n")

    while True:
        mode = questionary.select(
            "请选择操作模式:",
            choices=[
                questionary.Choice("1. 向量计算 (Excel → 向量文件)", value="embed"),
                questionary.Choice("2. 文本聚类 (向量文件 → 结果)", value="cluster"),
                questionary.Choice("3. 余弦相似度", value="similarity"),
                questionary.Choice("4. 查看/导出 SQLite 结果", value="result_export"),
                questionary.Choice("q. 退出", value="quit"),
            ]
        ).ask()

        if mode is None:
            # Esc 取消：防止误触直接退出，提示用户
            print("ℹ️ 如需退出程序，请选择「q. 退出」")
            continue

        if mode == "quit":
            break

        if mode == "embed":
            step_embed()
        elif mode == "cluster":
            step_cluster()
        elif mode == "result_export":
            step_result_export()
        else:
            step_similarity()

        print()  # 空行分隔

    # 退出前停留，保证日志可见（双击运行时窗口不会一闪而过）
    input("\n按回车键退出...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 再见！")
        input("\n按回车键退出...")
