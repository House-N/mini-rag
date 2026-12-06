RAG 生产语料目录
================

原来的 24 篇学习笔记已迁移到：E:/乱七八糟/ai实习计划/知识清单/
测试专用副本在：RAG/tests/fixtures/corpus/
当前生产语料为 18 篇三大项目联合技术文档，详见 00_项目知识库使用指南.md。

使用方法：
1. 把自己的 Markdown 文档放进本目录，每篇一个 .md 文件；
2. 每个文件第一行写 "# 标题"，第二行起写正文；
3. 运行 "D:/Anaconda/python.exe" scripts/build_index.py 重建索引；
4. 运行 "D:/Anaconda/python.exe" scripts/run_rag.py "你的问题" --mode crag --retriever hybrid。

注意：
- 当前只支持 .md，不支持 PDF / Word；PDF 需先转成 Markdown。
- 本目录为空时，build_index 会写空索引并提示；run_rag / run_eval 会给出友好提示。
- 旧评测集 eval/qa_eval*.jsonl 对应迁移前的 24 篇笔记，换语料后需要重新制作评测集。
