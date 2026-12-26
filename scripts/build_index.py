import argparse

from app.retrieval.indexer import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="离线构建岗位 JD 索引（Milvus Lite + BM25 chunk 缓存）")
    parser.add_argument("--data-dir", default="data/jds", help="JD 文本目录（.md / .txt）")
    parser.add_argument("--no-reset", action="store_true", help="不重建 collection，仅追加（开发调试用）")
    args = parser.parse_args()
    print(build_index(args.data_dir, reset=not args.no_reset))


if __name__ == "__main__":
    main()
