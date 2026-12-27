# 竞彩篮球（JCLQ）全玩法量化预测与 ≥1.70 倍推荐模型（quant-model V3.2）

## 云端巡检

### V4.5.2 运行核验

- `scan_health.json` 的 `ok` 表示本次未发现已检测的数据缺口，`degraded` 是已执行但覆盖有缺口，`failed` 是扫描失败。另看 `mail`、`source_health` 和 `gaps`。已有历史记录仍沿用当时定义。部分缺失不会让同一时段重复发信。
- 主源与 500.com 各保留完整的一行报价，缺场补入，冲突记录。官方开售表主入口异常时检查同站备用表，明确空盘不回退。无法确认官方开售时继续暂停单关，第三方过关报价会标明核验状态。伤停缺数或缺球员档案会标注待核。
- 跟踪已通知的 B 首选与抢盘参考。配对更换或失效时更新通知，参考配对的第二腿未达标，赛后独立核对，不混入正式结果。保留 V4.5.2 的选票顺序和阈值，严格模式仍可能含负模型期望值。大小分仅作对照，胜分差沿用原有单关分支。
- [大象比分公开赛程](https://www.dxvs.com/preview/basketball)用于第三方核价。仅在联赛、期号、场次、主客和开球时间一致时逐玩法对照。每场的 third_party_comparison 记录核价结果。single_agree 只表示第三方对相同价格给出相同单关标记，不能解锁官方单关。官方请求状态见 source_health.official_requests，第三方数据不计入 official。
- 非 NBA 先用 500，缺什么补什么。备用只读赛前页，按让分、总分、独赢、近况的顺序串行查询，遇限流停止。每家双边独立去水取中位数，排除体彩自身和统计行。切源分开记录。近况缓存半小时，跨赛间隔按日期估算。监控记录中的 non_nba_spread、non_nba_total、non_nba_moneyline、non_nba_form 分别表示各项可核实的比赛数。仅选 NBA 且 NBA 已有外盘时，慢速备用查询放在提醒判定之后。

由 GitHub Actions 独立运行。查看[正式任务](../../actions/workflows/jclq_monitor.yml)、[只读自检](../../actions/workflows/cloud_check.yml)和[北京时间巡检记录](data/monitor_state/scan_health.json)。记录中的 `time_cst` 为扫描开始时刻。空盘记 0，源异常记 null。邮件 `accepted` 仅表示 SMTP 接受。

- 按北京时间每天 11:00 开始，周一至周五 22:00 停止，周六、周日 23:00 停止。最后一轮分别为 21:50 和 22:50。常规每 10 分钟采样，周一至周五 20:46、周末 21:46 起每 3 分钟采样至主档停售。终审在 21:10 或 22:10 起首轮发送，最迟至 21:36 或 22:36 前。具体停售以实际场次为准。
- 每批最多 18 个串行班次，在 12:20、16:20、20:20 和晚间末轮后交接。主分支代码自检通过后和手动勾选接力时，首班只采一轮即交班。定时器在北京时间 10:46、14:46、18:46 申请后续批次，同一时刻只运行一批。没有递归启动或长期个人令牌。
- 晚间末轮后，仓库的 GitHub Actions 环境等待计时器负责跨夜，休息时不取行情、不发自动提醒、不记漏扫。环境 `jclq-break-780` 和 `jclq-break-720` 分别等待 780 和 720 分钟。若临时在休息时段启动，另有 `jclq-break-180` 与 `jclq-break-30` 两段短等待可用。每个班次都重新核对北京时间，计时器提前结束也不能提前抓取。
- 新班读取 main 最新去重状态。查看当天记录中 `run`、`batch`、`handoff_from`、`delay_seconds`、`missed` 确认实际交接、延迟秒数和未覆盖的时刻。跨日记录保存在 Git 历史里。源故障或发信未确认时，有足够时间会加一次重试。GitHub 排队或中断仍可能造成缺口，延迟时只取当前实盘。发信后写回前中断仍有重发风险。
- 外部唤醒可用已授权的 GitHub Actions workflow_dispatch 接口，指定 `jclq_monitor.yml`、`ref=main` 和 `relay=true`。普通手动单班仍可传 `watch_minutes`（0 至 265）。不传邮件开关即按规则静默。单独手动运行“云端自检”可验证实际抓取与 SMTP 登录，不会启动发布或发送测试信。
- 正式任务只使用 Actions Secrets 中的 `SMTP_HOST`、`SMTP_PORT`、`SMTP_USER`、`SMTP_PASS`、`NOTIFY_EMAIL`。仓库公开，勿提交收件地址或凭据。已发方案和复盘也会公开存入 `data/monitor_state/alert_results.json`。次日起优先按中国竞彩网场次 ID、编号、开赛时间核对近四天赛果。没有相关官方记录时，NBA 另按准确开赛时间和主客队匹配完赛库，冲突或缺项留待核实。
- 单关要求本轮抓取和中国竞彩网同时确认开售。官方接口不可用时单关停推，过关继续按当次第三方报价监测。核对覆盖见巡检记录的 `coverage`，单场状态见 `last_monitor_state.json`。外盘缺失时不会用默认值虚增庄家数。15、60、180 分钟的移动量和每小时变化率只在窗口前后 6 分钟有实测样本时计算。盘口变动原因是推测。信号和理论奖金不保证可售、命中或盈利。

以下为原模型说明，云端运行方式以上述配置和工作流为准。

覆盖**胜负（SF）**、**让分胜负（RFSF）**、**大小分（DXF）**与**12 档胜分差（SFC）**四大竞彩篮球玩法，并在代码底层硬性锁死 **每次交付推荐的可真实打票有效赔率 `≥ 1.70x`**。

## V3.2 核心架构（全模块闭环）

1. **多赛季官方数据抓取、六道零容错审计与真实竞彩历史库（`fetch_data.py` / `data_audit.py` / `market_monitor.py`）**
   - 覆盖 2023-24 至 2026-27 四个赛季 NBA 官方全量 Box Score 与开/收盘盘口（4,326 场通过闭合检验）。
   - 自动归档真实竞彩篮球历史官方盘口与 SP（`data/jclq_archive/jclq_historical_lines.csv`，已回填 542 场真实竞彩盘口，含 308 场 NBA）。
2. **88 维严格点时防泄露特征工程（`features.py`）**
   - 按精确开球时间 `tipoff_utc` 批次推进，88 维特征全部通过反事实未来篡改与同开球时刻隔离审计（`Max Diff == 0.0`）。
   - 融合 MOV-Elo、剥离对手攻防效率与节奏 EWMA、三分手感均值回归（本队 40% + 对手 65%）、四要素、**V3.2 非线性球风相克交叉项（罚球对撞 `ftr_clash_sum`、三分互射高方差 `three_pt_var_idx`、紧逼造失误压迫差、前板冲抢差）**以及**赛程情景因子（5天内同对手二番战、长连客归来首战腿软、连客深度）**。
3. **球员级在场影响力与老伤/新伤/GTD 隔夜盲窗引擎（`player_injury.py`）**
   - 增量缓存当季全部已完赛球员级 Box Score（`data/raw/espn_player_boxscores_2027.jsonl`）并实时拉取 ESPN 官方 30 队伤病名单（自动剔除季中交易离队旧将）。
   - **存量老伤去重（0 额外扣分）**：连休 `≥ 4` 场或近 8 场出勤 `≤ 2` 场的伤员自动标记 `已消化`；
   - **新增主力缺阵净值折算**：按经验贝叶斯收缩的每 36 分钟超越替补净值与近期出场权重，定量修正盲测净胜分与总分，并自动识别 `creator_wipeout`（缺阵主控占近期助攻份额 `≥ 40%`）；
   - **`21:36` 停售隔夜盲窗 GTD 期权风险**：对停售时挂 `Questionable / GTD` 的核心主力自动注入不确定性方差 $\sigma_{\text{GTD}}$，单边敞口过大且线差不足时前置红队拦截。
4. **多源持牌美盘共识、临盘变盘斜率与真实单关权限优化器（`market_monitor.py` / `ticket_optimizer.py`）**
   - 同时聚合 **DraftKings / FanDuel / BetRivers / BetMGM / HardRock / Market Consensus** 多源去水公允中位线与庄家间离散度，并追踪停售前分时加速斜率（`intraday_snapshots.jsonl`）。
   - **真实单关白名单硬校验**：实时解析竞彩 `SF / RFSF / DXF / SFC` 官方单关权限（平日未开让分/大小分单关时绝不输出打票机无法出票的伪单关，严格路由至双达标 `PARLAY_2X1 ≥ 1.70x`、`SFC_DUTCHING ≥ 1.70x` 或 `PASS` 空仓）。
   - **体彩“砍水不调盘”防线识别**：真实竞彩历史回测证实，当体彩已将水位砍至 `SP ≤ 1.68`（如 `1.60 / 1.65`）时，滞后准入门槛自动上调 `+1.0` 分；优先锁定 `SP ≥ 1.70` 的未砍水真滞后盘。
   - **小联赛物理隔离**：当在售 NBA `≥ 4` 场时默认开启 `nba_only=True`，彻底杜绝低透明度小联赛拖累主战场。

## 常用命令

```powershell
$env:PYTHONPATH = ".\src"

# 1. 运行全套 4 项单元测试（赔率数学、88维零时间泄露、优化器闸门、V3.2伤停/单关/斜率专项）
.\.venv\Scripts\python.exe .\tests\test_odds_math.py
.\.venv\Scripts\python.exe .\tests\test_no_leakage.py
.\.venv\Scripts\python.exe .\tests\test_ticket_optimizer.py
.\.venv\Scripts\python.exe .\tests\test_v32_upgrades.py

# 2. 回填/刷新真实竞彩历史终盘库并运行真实竞彩 SP 微观结构回测
.\scripts\backfill_jclq_history.ps1 -DaysBack 45
.\.venv\Scripts\python.exe -m jclq_model.real_jclq_backtest

# 3. 运行 4,326 场严格滚动时间前推回测与 A/B 基准对比
.\.venv\Scripts\python.exe -m jclq_model.backtest
.\.venv\Scripts\python.exe -m jclq_model.ab_benchmark_v31

# 4. 实时扫描今日竞彩在售全玩法盘口并输出 >=1.70x 推荐报告（自动抓取单关白名单、多源共识与实时球员伤停）
.\scripts\run_live_jclq.ps1 -MinOdds 1.70 -RefreshData
```
