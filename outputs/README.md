# 分析结果

| 目录 | 用途 |
| --- | --- |
| `runs/calculus_codebook_120s/` | 微积分视频的 120 秒研究代码本结果，包括 Envision 候选、ChatGPT 手势分类、头部动作和表情分析 |
| `runs/calculus_lecture/` | 微积分视频的 120 秒分析结果 |
| `runs/macroeconomics_lecture/` | 宏观经济学视频的 120 秒分析结果 |
| `validation/` | 自动或人工核验过的运行、原生模型和对象检测验证记录 |
| `archive/` | 历史版本、调试和未完成运行；用于追溯，不能当作最新验证结果 |

每次新分析使用 `runs/` 下的新目录，例如 `--output-dir outputs/runs/my_experiment`。
研究代码本输出使用 `codebook_frames.csv`、`codebook_events.csv` 和 `codebook_windows.csv`。
旧版分析的视频和表格以源视频文件名为前缀。输出字段见[研究代码本说明](../docs/behaviour_rules.md#merge-coverage-and-review)。

`native/hmad_workspace/` 中与本次运行的分析视频和 OpenFace CSV 完全相同的副本，
已改为指向同一 `native/` 目录内原文件的相对符号链接。复制单次实验时请复制整个实验目录，
并保留符号链接。各实验目录可独立保存；链接不跨实验目录。

元数据与 ELAN 媒体链接已同步到整理后的路径。历史日志保留原文，其中旧路径可通过
[整理记录](../docs/history/reorganization_manifest.json) 对照。结果文件不提交到 Git。
