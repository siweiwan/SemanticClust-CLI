import questionary
import pandas as pd
import numpy as np
import dashscope
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import sys
import os
from datetime import datetime
from dotenv import load_dotenv, set_key

# 配置文件路径
CONFIG_FILE = ".env"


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


def step_similarity():
    """步骤三：余弦相似度"""
    print(f"\n{'='*10} 余弦相似度 {'='*10}\n")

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

    def select_texts(title, texts):
        """可搜索的多选文本选择"""
        print(f"\n--- {title} ---")
        selected = set()

        while True:
            search_key = questionary.text("输入关键词搜索 (回车展示列表，f完成选择):").ask()

            if search_key.lower() == 'f':
                if not selected:
                    print("  ⚠️ 请先选择至少一条文本")
                    continue
                break

            display_texts = [(i, t) for i, t in enumerate(texts)
                             if search_key == "" or search_key.lower() in t.lower()]

            if not display_texts:
                print("  ⚠️ 没有找到匹配的文本")
                continue

            print(f"  找到 {len(display_texts)} 条匹配，当前已选 {len(selected)} 条")

            choices = []
            for i, text in display_texts:
                checked = i in selected
                choices.append(questionary.Choice(
                    f"[{i+1}] {text[:40]}",
                    value=i,
                    checked=checked
                ))

            page_selected = questionary.checkbox(
                "空格选中，回车确认，a全选:",
                choices=choices
            ).ask()

            if page_selected is not None:
                # 更新选择状态：保留不在显示列表中的项目，合并当前页面选择
                display_indices = set(i for i, _ in display_texts)
                selected = (selected - display_indices) | set(page_selected)
                print(f"  ✅ 已选择 {len(selected)} 条")

        if not selected:
            print("❌ 未选择任何文本"); return None

        print(f"📌 最终选择 {len(selected)} 条文本")
        return list(selected)

    selected_a = select_texts("选择第一批文本", texts)
    if selected_a is None:
        return

    selected_b = select_texts("选择第二批文本", texts)
    if selected_b is None:
        return

    # --- 5. 计算余弦相似度 ---
    print(f"\n⏳ 正在计算 {len(selected_a)} × {len(selected_b)} 相似度矩阵...")
    vec_a = embeddings[selected_a]
    vec_b = embeddings[selected_b]

    sim_matrix = cosine_similarity(vec_a, vec_b)

    # --- 6. 整理结果 ---
    results = []
    for i, idx_a in enumerate(selected_a):
        for j, idx_b in enumerate(selected_b):
            results.append((idx_a + 1, texts[idx_a], idx_b + 1, texts[idx_b], sim_matrix[i, j]))

    # 先按第一批文本序号排序，再按相似度降序
    results.sort(key=lambda x: (x[0], -x[4]))

    # --- 7. 输出结果 ---
    print("\n" + "=" * 80)
    print(f"{'排名':^4} | {'相似度':^8} | {'文本A':^30} | {'文本B':^30}")
    print("-" * 80)

    preview = results[:10]
    for rank, (idx_a, text_a, idx_b, text_b, sim) in enumerate(preview, 1):
        text_a_display = text_a[:28] + ".." if len(text_a) > 30 else text_a
        text_b_display = text_b[:28] + ".." if len(text_b) > 30 else text_b
        print(f"{rank:^4} | {sim:^8.4f} | [{idx_a}]{text_a_display:<28} | [{idx_b}]{text_b_display:<30}")

    print("=" * 80)
    if len(results) > 10:
        print(f"预览前 10 条，共 {len(results)} 个相似度对")
    else:
        print(f"共 {len(results)} 个相似度对")

    # 可选：保存到文件
    if questionary.confirm("是否保存结果到文件?", default=False).ask():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"SimilarityResult_{timestamp}.xlsx"

        result_df = pd.DataFrame(results, columns=['ID_A', 'Text_A', 'ID_B', 'Text_B', 'Similarity'])

        try:
            result_df.to_excel(output_file, index=False)
            print(f"✅ 已保存到: {os.path.abspath(output_file)}")
        except Exception as e:
            print(f"❌ 保存失败: {e}")


def main():
    print(f"\n{'='*10} 文本语义聚类交互工具 {'='*10}\n")

    while True:
        mode = questionary.select(
            "请选择操作模式:",
            choices=[
                questionary.Choice("1. 向量计算 (Excel → 向量文件)", value="embed"),
                questionary.Choice("2. 文本聚类 (向量文件 → 结果)", value="cluster"),
                questionary.Choice("3. 余弦相似度", value="similarity"),
                questionary.Choice("q. 退出", value="quit"),
            ]
        ).ask()

        if mode is None or mode == "quit":
            break

        if mode == "embed":
            step_embed()
        elif mode == "cluster":
            step_cluster()
        else:
            step_similarity()

        print()  # 空行分隔


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 再见！")
