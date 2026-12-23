# 第25册外项目链接梳理与 ABCD 源码本地化（2026-12-23）

## 用户要求与扫描结果

- 用户指出第四章的 CDS 处理代码链接指向 GitHub 外部地址，要求先遍历外项目链接，再决定本地化方式。
- 全书正文（不含历史 progress/research 的原始来源引用）：共有 65 个唯一 GitHub/raw 文件链接，出现 91 处，涉及 23 个仓库；其中不只是 ABCD，还包含 huggingface/trl、huggingface/transformers、huggingface/peft、zjunlp/EasyEdit、lime-RL/DCPO、Sheng-J/GAPO 等外部依赖与参考实现。
- 第四章正文：4 个外部项目链接全部指向 asappresearch/abcd（3 个数据/知识 JSON 和 1 个 utils/process.py）；其中 guidelines.json、kb.json、ontology.json 已有本地 data/ 副本，真正缺少的只有 utils/process.py。

## 处理决定与执行

- 因为全仓外项目链接并非全属于 ABCD，且第四章实际缺少的文件很少，采用“只下载需要的源码并注明来源”的方案，不克隆包含重复数据的整个 ABCD 仓库。
- 新增 projects-25-vertical-post-training/external/abcd/：
  - utils/process.py（固定 commit 6b8700ce67c6b37b062dd7a60abc76d7ef832a97，SHA-256 7850eb554a2307d73479b3d7d085839184b1471f6d9989bc7e1e77f1a9644249）
  - README.md（SHA-256 b08125bfdbeadd5b6086aabe5534cc2c8778cbd203de843eae0186ebf1cb549d）
  - LICENSE（SHA-256 3ab7e179a7f13027b7bc64293541f0e9beacca3701cade67fb8fce78c2d9317b）
  - SOURCE.md，记录来源仓库、固定 commit、原始 URL、哈希、本地 data/ 对应文件及许可边界。
- 将第25册正文中指向 asappresearch/abcd 的 README、LICENSE、guidelines、kb、ontology、process.py 链接改为本地相对路径（代码块里的下载命令 URL 保留）；第06、01、02、04、08、19、20章共7个文件被更新。
- 第四章正文补充本地备份和 SOURCE.md 入口；全书正文本地链接复核 320 个，0 个断链。

## 遗留

- 其他外部项目链接（TRL/PEFT/Transformers/EasyEdit 等）是依赖文档、版本源码或论文/仓库引用，不在本次 ABCD 源码本地化范围内，后续若需要离线复现再按需下载。

## 将三个 ABCD 辅助 JSON 统一移入 external/abcd（2026-12-23，用户补充）

- 将 data/guidelines.json、data/kb.json、data/ontology.json 移动到 projects-25-vertical-post-training/external/abcd/，与 README/LICENSE/process.py 放在同一外部来源目录；data/ 仅保留 abcd_v1.1.json.gz 原始压缩包。
- 更新第25册正文与项目 README 中的路径引用：第02、04、19、20章命令与链接、README 命令改为 projects-25-vertical-post-training/external/abcd/*.json；第二章说明改为辅助 JSON 与主数据分开存放。
- 更新 external/abcd/SOURCE.md，记录三个 JSON 已在本目录、完整压缩数据仍在 ../../../data/。
- 全书 Markdown 本地链接复核 321 个，0 断链；项目 manifest/configs 中指向上游 revision 的 data/*.json 字段作为上游路径元数据保留。

## 正文不写内部来源说明（2026-12-23，用户纠正）

- 用户指出：第四章正文不应告诉读者“本地备份在哪个内部目录、看 SOURCE.md”，正文只服务读者理解；来源登记应放在外部资产目录或配套项目目录的说明文件中。
- 已删除第四章该句本地备份/来源说明；新增 projects-25-vertical-post-training/README.md 展示目录与 external/abcd 来源入口；在 external/abcd/SOURCE.md 增加逐文件来源登记表（本地文件、上游路径、原始 URL、SHA-256）。
