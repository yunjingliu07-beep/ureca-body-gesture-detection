# 配置

从仓库根目录执行：

```sh
cp configs/classroom.example.json configs/classroom.local.json
python -m classroom_behaviour --config configs/classroom.local.json --show-scene
```

根据实际机位修改区域坐标和朝向。`*.local.json` 不提交到 Git。
研究代码本使用 `--pipeline codebook`，其 `codebook` 配置控制 Envision 候选检测、
身体手势分类和本地头部动作及表情规则。详见[研究代码本](../docs/behaviour_rules.md)。
场景区域、朝向和教具检测详见[旧版分析规则](../docs/legacy_review.md)。
