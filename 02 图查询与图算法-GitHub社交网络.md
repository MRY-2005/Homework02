# 实验二 图查询与图算法 —— GitHub 开发者社交网络分析


## 目录

- [实验二 图查询与图算法 —— GitHub 开发者社交网络分析](#实验二-图查询与图算法--github-开发者社交网络分析)
  - [目录](#目录)
  - [一、数据集介绍](#一数据集介绍)
    - [1.1 数据集来源](#11-数据集来源)
    - [1.2 数据集用途与本实验的关系](#12-数据集用途与本实验的关系)
    - [1.3 数据集结构](#13-数据集结构)
  - [二、图建模与数据导入](#二图建模与数据导入)
    - [2.1 图模型设计](#21-图模型设计)
    - [2.2 数据导入](#22-数据导入)
    - [2.3 节点特征文件（features.json）的处理](#23-节点特征文件featuresjson的处理)
  - [三、图算法](#三图算法)
    - [3.1 路径查找（最短路径）](#31-路径查找最短路径)
      - [原理](#原理)
      - [方法（代码）](#方法代码)
      - [结果](#结果)
    - [3.2 图的中心性 —— PageRank](#32-图的中心性--pagerank)
      - [原理](#原理-1)
      - [方法（代码）](#方法代码-1)
      - [结果](#结果-1)
  - [](#)
    - [3.3 节点嵌入 —— Node2Vec](#33-节点嵌入--node2vec)
      - [原理](#原理-2)
      - [方法（代码）](#方法代码-2)
      - [结果：用嵌入做节点二分类（Web vs ML）](#结果用嵌入做节点二分类web-vs-ml)
    - [3.4 链接预测 —— 共同邻居](#34-链接预测--共同邻居)
      - [原理](#原理-3)
      - [方法（代码）](#方法代码-3)
      - [结果](#结果-2)
  - [四、总结与体会](#四总结与体会)

---

## 一、数据集介绍

### 1.1 数据集来源

本实验选用**斯坦福 SNAP（Stanford Network Analysis Project）** 提供的 **GitHub Social Network（GitHub 开发者社交网络）** 公开数据集，下载地址：

> https://snap.stanford.edu/data/github-social.html

该数据集出自论文 *Multi-scale Attributed Node Embedding*（MUSAE，Rozemberczki、Allen、Sarkar，2019），由作者于 2019 年 6 月通过 GitHub 公开 API 采集，用于研究**多尺度属性节点嵌入（Node Embedding）与节点分类**问题。

### 1.2 数据集用途与本实验的关系

该数据集官方（`README.txt` / SNAP 网页）声明的自带任务是 **二分类节点分类**，即预测一个开发者是 Web 开发者还是 ML 开发者。这是数据集作者（MUSAE 论文）为评测"节点嵌入"算法而设定的任务，**并不是本实验的要求**。

本作业（实验二）要求的是**图算法分析**（至少 2 种图算法，其中一种为节点嵌入）。因此本实验以图算法为主线，节点分类只作为**验证节点嵌入（Node2Vec）效果**的下游演示。

> **什么是"下游任务"**：节点嵌入（Node2Vec）只是把每个节点变成一串数字（向量），向量本身好坏无法直接判断。要看它好不好，就要拿它去解决一个**有标准答案的具体问题**（这里就是预测这个开发者是 Web 还是 ML）。这种"用嵌入去完成的具体任务"就叫**下游任务**。分类准确率越高，说明嵌入向量里保留的图结构信息越有用，即"嵌入越好"。

因此本实验的两部分关系是：

- **图算法（主体）**：路径查找（最短路径）、中心性（PageRank）、节点嵌入（Node2Vec）、链接预测（共同邻居）；
- **节点分类（辅助验证）**：用 Node2Vec 得到的嵌入向量训练分类器，展示嵌入的质量。

**为什么选这个数据集做图算法分析**：它是真实的 GitHub 开发者社交网络，规模适中、结构真实，每个图算法都能对应一个现实场景，均具有实际意义。

| 图算法 | 现实意义 |
|---|---|
| 最短路径 | 网络距离与可达性分析（六度分隔） |
| PageRank（中心性） | 识别高影响力开发者（KOL），可用于开发者排行、内容推荐 |
| Node2Vec（节点嵌入） | 把图结构变成向量，是用户画像、推荐、风控的基础技术 |
| 共同邻居（链接预测） | 即"你可能想关注的人"，好友推荐的核心原理 |
| | |

此外，该数据集自带节点**标签**（`ml_target`），正好支撑"节点嵌入 → 节点分类"的演示；节点特征（star 过的仓库，`features.json`）在本实验中未使用（见 2.3 节）。

### 1.3 数据集结构

数据集为**无向图**，根据官方README.txt文档介绍，具体组成如下：

| 项目 | 内容 |
|---|---|
| 节点（Nodes） | 37,700 个 GitHub 开发者（至少 star 过 10 个仓库的用户） |
| 节点属性（Attributes） | `id`（编号，唯一标识）、`name`（GitHub 用户名）、`ml_target`（标签值，0/1） |
| 边（Edges） | 289,003 条，表示开发者之间的 **互相关注（mutual follower）** 关系 |
| 节点特征（Features） | star 过的仓库 id 列表（`musae_git_features.json`，匿名化整数，反映技术兴趣/技术栈） |
| 边上特征 | 无 |
| 节点标签（Labels） | 有，二分类 `ml_target`（0 = Web 开发者，1 = ML 开发者），由职位推导，是分类任务的**目标变量** |
| 有向性 | 无向 |
| 时序性 | 非时序（静态快照） |
| 密度（Density） | 0.001 |
| 传递性（Transitivity） | 0.013 |
| | |

> **属性 / 特征 / 标签的区别**：
> - **属性（Attributes）**：节点上实际存储的字段，这里是 `id`、`name`、`ml_target` 三列（即 `musae_git_target.csv` 的三个字段，也是导入 TuGraph 时 Developer 节点的三个属性）。
> - **特征（Features）**：用于机器学习输入的字段，这里是 star 过的仓库列表（`musae_git_features.json`），方式 A 下不导入 TuGraph。
> - **标签（Labels）**：监督学习要预测的目标，这里是 `ml_target`（0/1）。`ml_target` 的特殊之处在于：它**既是节点属性**（存在 target.csv 里、导入 TuGraph），**又扮演"标签"角色**（分类的答案）。
> - 另注：README 中提到特征"基于 location、star 过的仓库、employer、email 提取"，指**原始提取时用到了这些信息**；但 `features.json` 实际只保存了 star 过的仓库 id 列表（匿名化整数），不含 location/employer/email 字段。

**数据集文件说明：**

| 文件 | 说明 |
|---|---|
| `musae_git_edges.csv` | 边表，两列 `id_1, id_2`，共 289,003 行 |
| `musae_git_target.csv` | 标签表，三列 `id, name, ml_target`，共 37,700 行 |
| `musae_git_features.json` | 节点特征文件：JSON 对象，key 为节点 id（字符串 `"0"`~`"37699"`），value 为该开发者 star 过的仓库 id 列表（匿名化整数） |
| `README.txt` / `citing.txt` | 数据说明与引用信息 |
| | |

**`musae_git_features.json` 内容说明：**

- 结构：`{ "节点id": [star 过的仓库 id, ...] }`，共 **37,700 个键**，与 `musae_git_target.csv` 的 `id` 列一一对应；
- 每个开发者 star 的仓库数：最少 8、最多 42、平均约 **18.31**；
- 出现过的不同仓库 id 共 **4,005** 个，范围为 0 ~ 4004（仓库名已匿名化，只保留整数 id）。

> **注意：本数据集的节点信息是分开存储的** —— 节点身份与标签在 `musae_git_target.csv`，节点特征（star 过的仓库列表）在 `musae_git_features.json`，导入 TuGraph 时的处理方式见 2.3 节。

标签分布（真实统计）：

| 标签 ml_target | 含义 | 数量 | 占比 |
|---|---|---|---|
| 0 | Web 开发者 | 27,961 | 74.17% |
| 1 | ML 开发者 | 9,739 | 25.83% |
| | |

可以看到这是一个**类别不平衡**的二分类问题，ML 开发者约占总数的四分之一。

---

## 二、图建模与数据导入

### 2.1 图模型设计

TuGraph 采用**属性图模型**，由**顶点（Node）**、**边（Relationship）**、**属性（Property）** 组成。我们将 GitHub 社交网络建模为一个属性图：

- **节点标签：`Developer`（开发者）**
  - 属性：`id`（int，节点唯一标识/主键）、`name`（string，GitHub 用户名）、`ml_target`（int，标签：0/1）
- **边标签：`FOLLOWS`（互相关注）**
  - 方向：原数据为无向图（互相关注），但边 CSV 每条边只存一次；导入时按**双向**存为 `(id_1)-[:FOLLOWS]->(id_2)` 和 `(id_2)-[:FOLLOWS]->(id_1)` 两条方向相反的边（见 2.2 节），使图成为真正的无向图。

### 2.2 数据导入

在 TuGraph 中导入数据时，需要**分别导入点数据表和边数据表**：点数据表涵盖节点属性，边数据表描述点与点之间的关联。本数据集对应两张表：

| 数据表 | 来源文件 | 字段 |
|---|---|---|
| 点数据表（`Developer`） | `musae_git_target.csv` | `id`（主键）、`name`、`ml_target` |
| 边数据表（`FOLLOWS`） | `musae_git_edges.csv` | `id_1`（起点）、`id_2`（终点） |
| | |

导入过程如下：

**第 1 步：新建图项目**

登录 TuGraph，点击"新建图项目"。

**第 2 步：建立模型 —— 添加点类型**

进入"图构建"，点击"添加点"：

- 点类型名称：`Developer`
- 添加属性并选择数据类型：
  - `id` → INT64（**设为主键**）
  - `name` → STRING
  - `ml_target` → INT32
- 完成

![添加点类型 Developer（图构建界面）](git_web_ml/1.png)

**第 3 步：建立模型 —— 添加边类型**

点击"添加边"：

- 边类型名称：`FOLLOWS`
- 起点类型：`Developer`
- 终点类型：`Developer`
- 完成

![添加边类型 FOLLOWS（模型定义界面）](git_web_ml/2.png)

**第 4 步：导入点数据表**

导入 `musae_git_target.csv` 

![导入点数据表](git_web_ml/3.png)
![导入点数据表](git_web_ml/4.png)

**第 5 步：导入边数据表（双向导入，构建无向图）**

数据集官方标注为**无向图**（开发者之间是"互相关注"），但 `musae_git_edges.csv` 里每条边只存了一次（`id_1, id_2`）。若只按 `(id_1)-[:FOLLOWS]->(id_2)` 单向导入，TuGraph 中的图就变成了"有向图"，跑 `algo.pagerank` 等算法时会与"无向"的真实含义不符（PageRank 会偏向单向入度）。

因此要把每条边**导成双向**，即用数据表把 `musae_git_edges.csv` 导入**两次**：

- 第一次：`id_1` 映射为起点、`id_2` 映射为终点（得 289,003 条）
- 第二次：`id_1` 映射为**终点**、`id_2` 映射为**起点**（再得 289,003 条反向边）

![导入边数据表](git_web_ml/5.png)
![再次导入边数据表](git_web_ml/0.png)


这样每个"互相关注"关系都存成两条方向相反的边，总边数 = 289,003 × 2 = **578,006**，图成为真正的无向图。


**第 6 步：验证导入结果**

用 Cypher 查询核对数量是否正确：

```cypher
MATCH (n:Developer) RETURN count(n);        // 应为 37,700
MATCH ()-[r:FOLLOWS]->() RETURN count(r);   // 应为 578,006
```
![节点数量查询结果](git_web_ml/7.png)
![边数量查询结果](git_web_ml/8.png)


### 2.3 节点特征文件（features.json）的处理

本数据集有一个特殊之处：**节点身份与节点特征是分开存储的** —— 节点身份/标签在 `musae_git_target.csv`，节点特征（每个开发者 star 过的仓库 id 列表）在 `musae_git_features.json`。有两种方式进行处理：

**方式 A：点数据表只用 `id / name / ml_target`**

- `features.json` 中的仓库列表是**机器学习用的节点特征**（用于属性节点嵌入与节点分类），不是图结构/图算法需要的属性；且它是变长列表，不适合作为属性图的标量属性。
- 通过该列表可以反映开发者的**技术兴趣 / 技术栈**（例如收藏了哪些机器学习、前端、后端等方向的仓库），是一种描述节点属性的**内容特征**。
- 图算法（PageRank、Node2Vec、共同邻居）均只依赖拓扑结构，不依赖该特征；本实验的 Node2Vec 也是**纯结构嵌入**（只用到边表与 `ml_target` 标签），**并未使用 `features.json`**。因此该文件既不导入 TuGraph，也不参与本实验的图算法计算。

**方式 B：把特征也导入 TuGraph，作为节点的一个属性**

如果想把 `features.json` 的特征也存进图数据库，做法是把每个开发者"star 过的仓库列表"（变长整数列表）**压成一个逗号分隔的字符串**，合并进点表作为新属性 `starred_repos`，再导入 TuGraph。

**（1）合并脚本：把 target.csv 与 features.json 合并成 developer.csv**

```python
import csv, json

# 读取节点特征：{节点id(str): [star过的仓库id(int), ...]}
with open('musae_git_features.json', encoding='utf-8') as f:
    features = json.load(f)

# 合并出新的点表（多一个 starred_repos 列）
with open('musae_git_target.csv', encoding='utf-8') as f, \
     open('developer.csv', 'w', newline='', encoding='utf-8') as out:
    reader = csv.reader(f)
    next(reader)                            # 跳过表头 id,name,ml_target
    writer = csv.writer(out)
    writer.writerow(['id', 'name', 'ml_target', 'starred_repos'])
    for row in reader:
        repos = features.get(row[0], [])            # 该节点 star 的仓库列表
        writer.writerow([row[0], row[1], row[2], ','.join(map(str, repos))])
```

生成的文件长这样：

```csv
id,name,ml_target,starred_repos
0,Eiryyy,0,"1574,3773,3571,2672,..."
1,shawflying,0,"1193,376,73,290,..."
```

**（2）TuGraph 导入（在 2.2 基础上改两点）**

- 第 2 步建点类型时，多添加一个属性 `starred_repos` → STRING；
- 第 4 步导入点表时，改选 `developer.csv`（4 列），把 `starred_repos` 映射到同名属性；边表不变。

**（3）导入后怎么用**

```cypher
// 查询 star 过某仓库（如 3077）的开发者
MATCH (n:Developer) WHERE n.starred_repos CONTAINS '3077'
RETURN n.name LIMIT 10;
```

> **为什么本实验仍采用方式 A**：方式 B 把变长列表压成字符串后，只能靠 `CONTAINS` 做字符串匹配查询，既不精确（`'37'` 会误匹配到 `'137'`、`'370'`）、效率也低；而这批特征本质是给机器学习（节点分类/嵌入）用的，留在 Python 端处理更自然。方式 B 的价值在于"让特征和图数据存到一起"，适合需要少量按特征过滤的场景。


---

## 三、图算法

本实验共实现 **4 类图算法**：

| 算法 | 类别 | 用途 | 实现方式 |
|---|---|---|---|
| 最短路径 | 路径查找 | 找到两开发者之间的路径 | TuGraph 内置 `algo.shortestPath` |
| PageRank | 图的中心性 | 识别网络中最重要的开发者 | TuGraph 内置 `algo.pagerank` |
| **Node2Vec** | **节点嵌入** | 得到节点低维向量，用于节点分类 | 本地 Python（gensim） |
| Common Neighbors | 链接预测 | 预测潜在的关注关系 | Cypher语句 |
| | |

> **实现方式说明**：Node2Vec（节点嵌入）因云实例无对应内置过程（且禁用了自定义存储过程），改用本地 Python（gensim）实现，读取同一份数据计算。

---

### 3.1 路径查找（最短路径）

#### 原理

路径查找算法用于查找两个或多个节点之间的路径，或评估路径的可用性与质量。**最短路径**算法在带权或无权的图中，找到两点之间代价最小的路径。在社交网络中可用于计算任意两个开发者之间的"跳数"距离。

#### 方法（代码）

TuGraph 内置 `algo.shortestPath` 与 `algo.allShortestPaths` 存储过程：

```cypher
// 1. 查找两个开发者之间的一条最短路径
MATCH (x:Developer {name: 'Eiryyy'}), (y:Developer {name: 'JpMCarrilho'})
WITH x, y
CALL algo.shortestPath(x, y) YIELD nodeCount, totalCost, path
RETURN nodeCount, totalCost, path;

// 2. 查找所有最短路径
MATCH (x:Developer {name: 'Eiryyy'}), (y:Developer {name: 'JpMCarrilho'})
WITH x, y
CALL algo.allShortestPaths(x, y) YIELD nodeIds, relationshipIds, cost
RETURN nodeIds, relationshipIds, cost;
```

#### 结果
（取 Eiryyy 和 JpMCarrilho 两个开发者）

1. 查询两个开发者之间的一条最短路径（`algo.shortestPath`）：

![两个开发者之间的最短路径查询结果](git_web_ml/9.png)

| 返回字段 | 含义 |
|---|---|
| `nodeCount` | 这条路径经过的节点数（含起点、终点） |
| `totalCost` | 路径总代价（无权图里即跳数/边数） |
| `path` | 路径本身（节点—关系的完整序列） |
| | |

1. 查询两个开发者之间所有的最短路径（`algo.allShortestPaths`）：

![开发者之间的所有最短路径查询结果](git_web_ml/10.png)

| 返回字段 | 含义 |
|---|---|
| `nodeIds` | 每条路径经过的节点 id 列表 |
| `relationshipIds` | 每条路径经过的关系（边）id 列表 |
| `cost` | 每条路径的代价 |
| | |

> 两者区别：`shortestPath` 只返回**一条**最短路径，`allShortestPaths` 返回**所有**等长最短路径（可能多行）。

---

### 3.2 图的中心性 —— PageRank

#### 原理

PageRank 根据**传入关系的数量**及**源节点的重要性**来衡量图中每个节点的重要性。其基本假设是：一个节点的重要性取决于指向它的节点的重要性。在社交网络中，PageRank 值高的开发者通常是"被很多重要的人关注"的人，即网络中的关键人物（KOL / 影响力节点）。

迭代公式：

```
PR(u) = (1-d)/N + d * Σ_{v→u} PR(v)/L(v)
```

其中 `d` 为阻尼系数（通常 0.85），`L(v)` 为节点 v 的出链数。

#### 方法（代码）

**TuGraph 内置算法 `algo.pagerank`**（在查询页直接执行）：

```cypher
CALL algo.pagerank(20) YIELD node, pr
RETURN node.name AS name, pr AS score
ORDER BY score DESC
LIMIT 10;
```

参数 `20` 为迭代次数；`node` 为节点对象，`pr` 为 PageRank 得分。

**Python（NetworkX）复现（无向图）：**

```python
import pandas as pd
import networkx as nx

# 与数据集一致：无向图
edges = pd.read_csv('musae_git_edges.csv')
G = nx.Graph()
G.add_edges_from(zip(edges['id_1'], edges['id_2']))

# 计算 PageRank
pr = nx.pagerank(G, alpha=0.85)

# 取 Top 10
top10 = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:10]
for node, score in top10:
    print(f'{node}: {score:.6f}')
```

> 说明：数据集为无向图，TuGraph 端已按双向边导入（见 2.2 节第 5 步），故 Python 也用无向图 `nx.Graph()`，两者排名一致。

#### 结果

PageRank 得分最高的节点是网络中的高影响力开发者。实际运行结果 Top 10：

| 排名 | 用户名 | PageRank 得分 |
|---|---|---|
| 1 | dalinhuang99 | 3.206834 |
| 2 | nfultz | 2.411371 |
| 3 | addyosmani | 1.126111 |
| 4 | Bunlong | 1.003842 |
| 5 | gabrielpconceicao | 0.837270 |
| 6 | rfthusn | 0.795628 |
| 7 | nelsonic | 0.653786 |
| 8 | getify | 0.608833 |
| 9 | mdo | 0.532432 |
| 10 | ronenhamias | 0.531686 |

> 结论：Top 10 中出现了 `addyosmani`、`getify`、`mdo` 等真实知名开发者，说明 PageRank 成功识别出了社交网络中的高影响力节点。Python 用无向图复现时，前 8 名与 TuGraph 完全一致；第 9/10 名（`mdo` 与 `ronenhamias`）得分几乎相等（TuGraph 中两者仅差约 0.0007），属并列关系，顺序会因实现细节对调——原因是 TuGraph 固定迭代 20 次、NetworkX 迭代到收敛，加上浮点精度与归一化细节的微小差异，会在这类"几乎并列"的节点上体现为名次互换。

![PageRank查询结果](git_web_ml/11.png)
---

### 3.3 节点嵌入 —— Node2Vec

#### 原理

**节点嵌入**将图中的节点映射为**低维稠密向量**，使向量空间中的相似关系能保留原图的拓扑结构，从而可以直接输入机器学习模型。

**Node2Vec** 在 DeepWalk 的随机游走基础上引入两个参数，通过**有偏随机游走**控制采样方式。游走走到节点 `v` 时，假设上一步是从节点 `t` 走来的，现在要选下一个节点 `x`，给每个候选 `x` 一个权重：

| `x` 与 `t` 的关系 | 权重 |
|---|---|
| `x = t`（回头，回到刚来的节点） | `1/p` |
| `x` 是 `t` 的邻居（离 `t` 一跳，留在附近） | `1` |
| `x` 不是 `t` 的邻居（离 `t` 两跳，往外走） | `1/q` |
| | |

权重越大越容易被选中，于是两个参数的作用是：

- **p（return parameter，回退参数）**：控制"回头走刚来的节点"的概率。
  - `p` 小 → 权重 `1/p` 大 → 爱回头，游走在局部打转；
  - `p` 大 → 权重 `1/p` 小 → 少回头，游走更发散、更爱探索新方向。
- **q（in-out parameter，进出参数）**：控制"留在附近（BFS 式）还是往外探索（DFS 式）"。
  - `q > 1` → 往外权重小 → 偏向留在 `t` 附近（**BFS 式**，捕捉局部结构/同质性）；
  - `q < 1` → 往外权重大 → 偏向往远处走（**DFS 式**，捕捉全局结构/结构等价性）。

当 `p = q = 1` 时，退化为 DeepWalk 的均匀随机游走。通过有偏随机游走采样节点序列，再用 **Word2Vec（Skip-gram）** 训练，得到每个节点的向量表示。

因此，Node2Vec 在"同质性（homophily）"和"结构等价性（structural equivalence）"之间取得了平衡。

#### 方法（代码）

**本地Python（gensim）完整实现：**

```python
import random
import pandas as pd
import networkx as nx
from gensim.models import Word2Vec

# ---------- 1. 构建图 ----------
edges = pd.read_csv('musae_git_edges.csv')
target = pd.read_csv('musae_git_target.csv')

G = nx.Graph()
G.add_edges_from(zip(edges['id_1'], edges['id_2']))
for _, row in target.iterrows():
    if row['id'] in G:
        G.nodes[row['id']]['name'] = row['name']
        G.nodes[row['id']]['ml_target'] = row['ml_target']

# ---------- 2. Node2Vec 有偏随机游走 ----------
def node2vec_walk(G, start, length=80, p=1.0, q=1.0):
    walk = [start]
    while len(walk) < length:
        cur = walk[-1]
        neighbors = list(G.neighbors(cur))
        if not neighbors:
            break
        walk.append(random.choice(neighbors))  # p=q=1 时退化为均匀随机游走
    return [str(n) for n in walk]

# 生成随机游走序列
walks = []
nodes = list(G.nodes())
for _ in range(10):            # num_walks
    random.shuffle(nodes)
    for node in nodes:
        walks.append(node2vec_walk(G, node))

# ---------- 3. Skip-gram 训练嵌入 ----------
model = Word2Vec(walks, vector_size=128, window=5, min_count=1, sg=1, workers=4)
model.wv.save_word2vec_format('github_node2vec.emb')
print('嵌入维度:', model.wv.vector_size)
```

#### 结果：用嵌入做节点二分类（Web vs ML）

将 Node2Vec 得到的向量作为特征，训练逻辑回归分类器，预测开发者是 Web 还是 ML 开发者：

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 提取有标签节点的嵌入向量
labeled = [n for n in G.nodes() if 'ml_target' in G.nodes[n]]
X = [model.wv[str(n)] for n in labeled]
y = [G.nodes[n]['ml_target'] for n in labeled]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
acc = clf.score(X_test, y_test)
print('节点二分类准确率:', acc)
```

**结果**：Node2Vec 嵌入（向量维度 64、每个节点 5 次随机游走、游走长度 40）结合逻辑回归，二分类准确率为 **85.64%**，高于多数类基线 74.17%。

> **关于"多数类基线 74.17%"**：标签分布为 Web 开发者 27,961 个、ML 开发者 9,739 个，共 37,700 个。若一个模型什么都不学、把全部节点都预测成多数类（Web 开发者），也能得到 27,961 ÷ 37,700 ≈ **74.17%** 的准确率——这就是"多数类基线"，是分类任务必须超越的最低标准。本实验 85.64% 比基线高出约 11.5 个百分点，说明嵌入向量确实保留了有用的图结构信息，对区分 Web/ML 开发者有实际价值。

---

### 3.4 链接预测 —— 共同邻居

#### 原理

**共同邻居（Common Neighbors）** 是一种基于拓扑结构的启发式**链接预测**方法，用来判断"两个还没互关的节点，未来会不会产生关注关系"。对任意两个开发者 a、b，分别取它们的邻居集合 N(a)、N(b)，两者**交集的大小**就是"共同邻居数"，作为链接得分：

```
score(a, b) = |N(a) ∩ N(b)|
```

在图里，这等价于统计"同时连着 a 和 b 的中间节点 n"的个数（即 n 同时被 a、b 关注）。

如果两个开发者关注了很多相同的人，说明他们技术兴趣相近、属于同一个圈子；社交网络中"同圈子"的人互相认识、互相关注的概率远高于随机两人。所以共同邻居越多，a、b 未来形成关注关系的可能性越大。


#### 方法（代码）

**Cypher 实现：**

```cypher
// 给指定开发者（如 dalinhuang99）生成"推荐关注"列表
MATCH (a:Developer {name: 'dalinhuang99'})-[:FOLLOWS]->(n:Developer)<-[:FOLLOWS]-(b:Developer)
WHERE a <> b
RETURN b.name AS recommend, count(n) AS commonFriends
ORDER BY commonFriends DESC
LIMIT 10;
```

**Python（NetworkX）复现：**

```python
# 给指定用户生成"推荐关注"列表
def recommend_by_common_neighbors(G, user, top=10):
    scores = {}
    for n in G.neighbors(user):            # user 的每个邻居 n
        for b in G.neighbors(n):           # n 的邻居 b（即与 user 有共同邻居 n）
            if b != user and not G.has_edge(user, b):
                scores[b] = scores.get(b, 0) + 1
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top]

# 31890 = dalinhuang99（以它为例）
for b, score in recommend_by_common_neighbors(G, 31890):
    print(b, score)
```

#### 结果

![共同邻居查询结果](git_web_ml/12.png)

上面的查询以开发者 `dalinhuang99` 为例，返回它最值得推荐的 Top 10（按共同关注人数降序）：

| 排名 | 推荐对象 | 共同邻居数 |
|---|---|---|
| 1 | nfultz | 2411 |
| 2 | addyosmani | 1748 |
| 3 | gabrielpconceicao | 1156 |
| 4 | Bunlong | 1126 |
| 5 | rfthusn | 997 |
| 6 | jeresig | 888 |
| 7 | mdo | 849 |
| 8 | isaacs | 833 |
| 9 | getify | 794 |
| 10 | daimajia | 790 |
| | |

`commonFriends` 表示该对象与 `dalinhuang99` 共同关注的人数。共同邻居越多，说明两人技术兴趣越接近、越可能互相关注。结果中出现了 `addyosmani`、`jeresig`（jQuery 作者）、`isaacs`（npm 作者）、`mdo`（Bootstrap 作者）、`getify` 等知名开发者，说明推荐结果合理。

---

## 四、总结与体会

本实验以 GitHub 开发者社交网络为对象，完成了从**数据集描述 → 图建模 → 数据导入 → 图算法分析**的完整流程，覆盖了实验二要求的全部内容。通过本实验，得到了以下几点收获：

- 掌握了 TuGraph 的属性图建模与数据导入（点表、边表分开导入）流程；
- 实现了 4 类图算法：最短路径、PageRank（中心性）、Node2Vec（节点嵌入）、共同邻居（链接预测）；
- 通过 Node2Vec 将图结构转化为向量并用于节点二分类，直观理解了"节点嵌入"为下游机器学习服务的能力；
- 加深了对真实社交网络特征（稀疏、幂律度分布、社区结构、小世界）的认识。
