# ABCD 外部源码本地备份

来源：ASAPP 官方仓库 https://github.com/asappresearch/abcd

固定版本（commit）：6b8700ce67c6b37b062dd7a60abc76d7ef832a97

本目录保存第 25 册当前引用需要的官方源码/说明文件以及三个辅助 JSON 文件，不整体复制数据目录（完整压缩数据仍保存在仓库根目录 data/ 下）：

- utils/process.py：官方 CDS 样本转换脚本，SHA-256 7850eb554a2307d73479b3d7d085839184b1471f6d9989bc7e1e77f1a9644249；原始地址 https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py
- README.md：官方说明，SHA-256 b08125bfdbeadd5b6086aabe5534cc2c8778cbd203de843eae0186ebf1cb549d；原始地址 https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md
- LICENSE：官方 MIT 许可证文本，SHA-256 3ab7e179a7f13027b7bc64293541f0e9beacca3701cade67fb8fce78c2d9317b；原始地址 https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/LICENSE

辅助 JSON（与固定 commit 同一版本）已移入本目录：

- guidelines.json
- kb.json
- ontology.json

完整压缩数据文件保存在 ../../../data/：

- data/abcd_v1.1.json.gz

许可说明：来源仓库包含 MIT LICENSE，但 README 未逐项说明数据资产适用许可；本备份用于个人学习与工程复现，不改变原始许可范围，也不把本地备份当作再分发授权。

## 来源逐项登记

| 本地文件 | 上游固定路径 | 来源 URL | 本地说明 |
| --- | --- | --- | --- |
| guidelines.json | data/guidelines.json | https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json | 流程指引 JSON，SHA-256 9264557941df24fe075138a632a2345172971573124a354ccb2ceee2a12e4c2a |
| kb.json | data/kb.json | https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/kb.json | 动作知识库 JSON，SHA-256 7b1cdb1002e3353451f9a3c3f389f1eabd8ae5d46c1d76f567c71819711f3857 |
| ontology.json | data/ontology.json | https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/ontology.json | 动作/意图本体 JSON，SHA-256 2e1c1d763518ba084ada7f7bc8b54f0b489c81da3b170875cf9340891e06524c |
| README.md | README.md | https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md | 官方说明，SHA-256 b08125bfdbeadd5b6086aabe5534cc2c8778cbd203de843eae0186ebf1cb549d |
| LICENSE | LICENSE | https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/LICENSE | 官方 MIT 许可证文本，SHA-256 3ab7e179a7f13027b7bc64293541f0e9beacca3701cade67fb8fce78c2d9317b |
| utils/process.py | utils/process.py | https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py | 官方 CDS 样本转换脚本，SHA-256 7850eb554a2307d73479b3d7d085839184b1471f6d9989bc7e1e77f1a9644249 |

以上文件均来自 asappresearch/abcd 的固定提交 6b8700ce67c6b37b062dd7a60abc76d7ef832a97；未修改文件内容以保留原始来源可核对性。
