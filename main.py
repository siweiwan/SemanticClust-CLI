import questionary
import pandas as pd
import numpy as np
import dashscope
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import normalize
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

def get_embeddings(texts, api_key, model_name, dimension):
    dashscope.api_key = api_key
    try:
        resp = dashscope.TextEmbedding.call(
            model=model_name,
            input=texts,
            dimension=dimension
        )
        if resp.status_code != 200:
            raise Exception(resp.message)
        return np.array([item['embedding'] for item in resp.output['embeddings']])
    except Exception as e:
        print(f"\n❌ API 调用失败: {e}")
        # 如果是 Key 错误，建议用户检查保存的文件
        if "Authentication" in str(e):
            print(f"💡 提示：如果 API Key 填写错误，请手动修改或删除 {CONFIG_FILE} 文件。")
        sys.exit(1)

def is_float(value):
    try:
        float(value)
        return True
    except:
        return False

def main():
    print(f"\n{'='*10} 文本语义聚类交互工具 {'='*10}\n")

    # --- 1. API 配置 (含持久化逻辑) ---
    api_key = load_or_ask_api_key()

    model_name = questionary.text("2. 请输入模型名称:", default="text-embedding-v4").ask()
    dim_str = questionary.text("3. 请输入维度 (dimension):", default="1024").ask()
    dimension = int(dim_str) if dim_str.isdigit() else 1024

    # --- 2. 文件配置 ---
    input_file = questionary.path("4. 请输入或拖入 Excel 文件路径:").ask()
    if not input_file or not os.path.exists(input_file):
        print("❌ 文件不存在"); return

    # --- 3. 算法配置 ---
    algo = questionary.select(
        "5. 请选择聚类算法:",
        choices=[
            questionary.Choice("KMeans (指定分组数量)", value="kmeans"),
            questionary.Choice("DBSCAN (自动发现分组)", value="dbscan"),
        ]
    ).ask()

    final_params = {
        "model": model_name,
        "dimension": dimension,
        "algorithm": algo
    }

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

    # --- 4. 执行计算 ---
    print("\n⏳ 正在读取 Excel 数据...")
    try:
        # 读取第一列数据，跳过可能的空值
        df = pd.read_excel(input_file, usecols=[0]).dropna()
        texts = df.iloc[:, 0].astype(str).tolist()
    except Exception as e:
        print(f"❌ 读取失败: {e}"); return

    if not texts:
        print("❌ 文件中没有有效文本"); return

    print(f"📡 正在获取向量 (共 {len(texts)} 条)...")
    embeddings = get_embeddings(texts, api_key, model_name, dimension)
    embeddings = normalize(embeddings)

    print(f"🧠 正在进行 {algo} 聚类计算...")
    if algo == 'kmeans':
        model = KMeans(n_clusters=final_params['n_clusters'], random_state=0, n_init='auto')
    else:
        model = DBSCAN(eps=final_params['eps'], min_samples=2, metric='cosine')
    
    labels = model.fit_predict(embeddings)

    # --- 5. 多 Sheet 输出 ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"ClustResult_{timestamp}.xlsx"
    
    df['类别ID'] = labels
    df = df.sort_values(by='类别ID')
    
    args_df = pd.DataFrame(list(final_params.items()), columns=['Parameter', 'Value'])
    args_df.loc[len(args_df)] = ["ProcessTime", timestamp]

    try:
        with pd.ExcelWriter(output_filename, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Result', index=False)
            args_df.to_excel(writer, sheet_name='Args', index=False)
        
        print("\n" + "✨"*15)
        print(f"✅ 处理成功！文件已生成。")
        print(f"📂 路径: {os.path.abspath(output_filename)}")
        print("✨"*15)
    except Exception as e:
        print(f"❌ 保存失败: {e}")

    input("\n按 Enter 键退出...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 用户手动退出")