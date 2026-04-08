import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split
from scipy import stats
import os

# 设置绘图风格
plt.rcParams['font.sans-serif'] = ['SimHei'] # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False   # 用来正常显示负号
sns.set(style="whitegrid")
def data_analysis(file_in_path, metadata_path,outpath):
    os.makedirs(outpath, exist_ok=True)
    # 1. 加载定量数据文件 (Results file)
    # 假设第一列是代谢物ID (Feature)，其余列为样本
    data_df = pd.read_csv(file_in_path, sep='\t', index_col=0)

    # 转置数据框，使其变为: 行是样本，列是代谢物
    X = data_df.T  # X is now [n_samples, n_features]

    # 2. 从元数据文件中提取样本分组信息
    # 您需要解析 mwTab 文件中的 #SUBJECT_SAMPLE_FACTORS 段落
    # 为简化，这里假设您已手动创建了一个简单的分组字典或CSV
    # 示例：sample_groups = {'M1': 'AIS', 'M2': 'AIS', ..., 'N2': 'HC', 'N3': 'HC', ...}
    X.columns = X.columns.astype(str)
    # 更可靠的方法是直接从您上传的mwTab文件中解析
    def parse_sample_factors(mwtab_file):
        """从mwTab文件中解析样本和分组信息"""
        sample_to_group = {}
        with open(mwtab_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # 找到 #SUBJECT_SAMPLE_FACTORS 段落的开始
        start_idx = None
        for i, line in enumerate(lines):
            if line.startswith('#SUBJECT_SAMPLE_FACTORS'):
                start_idx = i + 1
                break

        if start_idx is None:
            raise ValueError("未找到 #SUBJECT_SAMPLE_FACTORS 段落")

        # 读取该段落直到遇到下一个以#开头的行
        for line in lines[start_idx:]:
            if line.startswith('#'):
                break
            if line.strip() and not line.startswith('Sample Name'):
                parts = line.strip().split('\t')
                if len(parts) < 4:
                    continue
                sample_name = parts[1]
                factors = parts[2:5]  # 第三列
                factors = ''.join(factors)  # 将多个因素合并为一个字符串
                # 提取Sample_type
                group = 'Unknown'
                for item in factors.split('|'):
                    item = item.strip()
                    if item.startswith('Sample_type:'):
                        group = item.split(':', 1)[1].strip()
                        break
                sample_to_group[sample_name] = group

        return sample_to_group
    # 解析分组
    sample_groups = parse_sample_factors(metadata_path)

    # 创建目标变量 y (标签)
    y = pd.Series([sample_groups.get(sample, 'Unknown') for sample in X.index], index=X.index)
    print(outpath,y.value_counts())
    # print(sample_groups)

    # 1. 删除全 NaN 列（无信息量）
    X = X.dropna(axis=1, how='all')

    # 2. 用每列最小正值的一半填充剩余 NaN
    # 先将 0 视为缺失（可选，根据实验设计）
    # X = X.replace(0, np.nan)

    col_min = X.min()
    col_min_half = col_min / 2
    col_min_half = col_min_half.clip(lower=1e-9)  # 防止 min 为负或 0
    X_filled = X.fillna(col_min_half)

    # 3. 确保所有值 > 0（处理可能残留的 0 或负值）
    X_filled = X_filled.clip(lower=1e-9)

    # 4. 对数转换 (Log Transformation)
    # 代谢物数据通常呈右偏分布，对数转换使其更接近正态分布，减少极端值影响。
    # 需要确保所有值都大于0
    X_log = np.log(X_filled)

    # 5. 标准化 (Scaling)
    # PCA等算法对量纲敏感，必须进行标准化。
    # **Pareto Scaling** 是代谢组学中常用的方法：`(x - mean) / sqrt(std)`
    # 它介于 Auto-scaling (Z-score) 和 no scaling 之间，能保留一些高丰度代谢物的信息。
    # 这里我们先用最常用的 **Auto-scaling **(Z-score)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)
    X_scaled = pd.DataFrame(X_scaled, index=X.index, columns=X.columns)

    # 6. 最终检查
    assert not X_scaled.isna().any().any(), "标准化后仍存在 NaN！"


    # 执行PCA
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)

    # 创建PCA结果DataFrame，方便绘图
    pca_df = pd.DataFrame(
        data=X_pca,
        columns=[f'PC{i+1}' for i in range(X_pca.shape[1])],
        index=X.index
    )
    pca_df['Group'] = y.values

    # 绘制PCA散点图 (PC1 vs PC2)
    plt.figure(figsize=(10, 8))
    sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='Group', s=100)
    plt.title('PCA Score Plot (PC1 vs PC2)')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} Variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} Variance)')
    plt.legend(title='Group')
    plt.savefig(outpath+'/pca_score_plot.png', dpi=300)

    # 查看各主成分解释的方差比例
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(pca.explained_variance_ratio_) + 1), pca.explained_variance_ratio_, 'bo-')
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Scree Plot')
    plt.grid(True)
    plt.savefig(outpath+'/scree_plot.png', dpi=300)

    # 获取载荷矩阵
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

    # 创建载荷DataFrame
    loadings_df = pd.DataFrame(
        loadings,
        columns=[f'PC{i+1}' for i in range(loadings.shape[1])],
        index=X.columns  # X.columns 是代谢物名称
    )

    # 例如，查看对PC1贡献最大的前20个代谢物
    top_contributors_pc1 = loadings_df['PC1'].abs().sort_values(ascending=False).head(20)
    top_contributors_pc1_with_sign = loadings_df.loc[top_contributors_pc1.index, 'PC1']

    # 将结果保存为CSV文件
    top_contributors_pc1_with_sign.to_csv(outpath+'/top_metabolites_PC1.csv', header=['Loading'])

    # print("对PC1贡献最大的前20个代谢物:")
    # print(top_contributors_pc1_with_sign)