"""全局配置：路径、API key 加载（支持 .env 文件与环境变量两种方式）。"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = PROJECT_ROOT / "eval"
RUNS_DIR = PROJECT_ROOT / "runs"


def _load_dotenv() -> None:
    """极简 .env 加载器（避免引入 python-dotenv 依赖）。已存在的环境变量优先。"""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

def _valid_key(raw: str) -> str:
    """过滤 .env.example 的占位 key / 明显无效的 key。

    踩坑：用户直接 `copy .env.example .env` 时，占位符 `sk-xxxxxxxx` 会被当成
    有效 key，导致离线兜底被跳过、每次运行都去请求真实 API 并报 401。
    这里把占位串统一视为「未配置」，保证零成本路径永远可达。
    """
    key = raw.strip().strip('"').strip("'")
    low = key.lower()
    if not key or "xxxx" in low or key.startswith("sk-xxx") or low in {
        "your-key", "your_api_key", "changeme", "todo", "none", "null",
    }:
        return ""
    return key


# ---- LLM（生成环节）----
DEEPSEEK_API_KEY = _valid_key(os.getenv("DEEPSEEK_API_KEY", ""))
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()
LLM_TEMPERATURE = 0.3          # 生成端；重排打分必须另用 0.0（见下）

# ---- Embedding（向量检索环节）----
EMBEDDING_API_BASE = os.getenv("EMBEDDING_API_BASE", "").strip()
EMBEDDING_API_KEY = _valid_key(os.getenv("EMBEDDING_API_KEY", ""))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "").strip()

# ---- 切分超参数 ----
CHUNK_MAX_CHARS = 450
CHUNK_MIN_CHARS = 120
CHUNK_OVERLAP_CHARS = 60       # 相邻 chunk 的重叠字符数（避免语义被边界切断）

# ---- 检索 / 重排超参数 ----
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60                     # Reciprocal Rank Fusion 常数
MMR_LAMBDA = 0.7               # MMR 相关性/多样性权衡（1=纯相关，0=纯多样）
CONTEXT_MAX_CHARS = 2400       # 送入 LLM 的上下文总预算（上下文压缩）

# ---- LLM pointwise 重排打分（与生成端分开配置）----
# 工业实践：打分必须确定性，否则同一 query 的重排顺序会随机抖动。
LLM_RERANK_TEMPERATURE = 0.0
# pointwise 天然可并行：N 条候选并发请求，单条失败隔离，不拖垮整批。
RERANK_MAX_WORKERS = 8
# 解析/调用失败时的统一保守分。绝不回退上游粗排分：BM25(无上界)、
# RRF(~0.01)、余弦(0~1) 与 0-10 的 LLM 分不同量纲，回退会把噪声顶到最前。
RERANK_FAILURE_SCORE = 0.0

# ---- 两阶段检索（工业标配：粗召回大池 → 精排小池）----
# 教学实现常见错误：先取 top_k=4 再重排这 4 条，重排器没有任何改写排序的空间。
# 工业实现必须让候选池 ≫ 最终 k：召回 20~100 条，重排后取 4~8 条。
RETRIEVE_FETCH_K = 20          # 粗召回条数（重排候选池）
RERANK_MAX_CANDIDATES = 50     # 单次重排的候选上限（LLM reranker 的成本闸门）
MAX_CHUNKS_PER_DOC = 2         # 同一篇文档最多占几个上下文位（防止 top-k 被一篇占满）

# ---- 外部调用的可靠性（超时 / 重试 / 退避）----
LLM_TIMEOUT_S = 30             # 单次生成请求超时
LLM_MAX_RETRIES = 2            # 失败重试次数（首次之外）
LLM_BACKOFF_BASE_S = 0.5       # 指数退避基数：0.5s, 1s, 2s...
EMBEDDING_TIMEOUT_S = 20
EMBEDDING_MAX_RETRIES = 2
EMBEDDING_BATCH_SIZE = 16      # 批量请求条数（逐条请求在语料变大时直接打爆 QPS）
EMBEDDING_CACHE_SIZE = 512     # 进程内 embedding 缓存条目数（query 重复率高的场景收益明显）
# 离线覆盖率门控阈值。实测（runs/eval_report.md）：可回答问题最低 0.23、
# 不可回答最高 0.97，分布完全重叠 —— 词面统计原理上判断不了语义，
# 所以这里只当「极端兜底」（查询词一个都没命中时拦一下），不当语义判据。
# 真正的语义门控由 LLM judge 承担（配置 DEEPSEEK_API_KEY 后自动启用）。
CRAG_COVERAGE_THRESHOLD = 0.2
CRAG_MIN_SCORE = 0.0           # 检索分数下限门控（top-1 分数为 0 视为检索失败）
