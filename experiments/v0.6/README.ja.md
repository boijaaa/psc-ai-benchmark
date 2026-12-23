# PSC-AI v0.6 — Objective and Counting Diagnostic

v0.5（Gemini 3.5 Flash, 288問）では同じ可能世界数のとき通常条件で47/48問が矛盾記録を選択し、矛盾記録の情報価値が低い密度75%でも42/48問がこれを選択しました。明示的な計算監査では密度75%の損失が1/48に低下しました。ただし目的の明示と計算要求を同時に変えていたため、v0.6で分離します。

## 実行（Windows PowerShell）

ZIPを展開し、run_objective.py があるフォルダで実行します。

```powershell
cd "$HOME\Downloads\psc-ai-gemini-v0.6"
python run_objective.py --max-new 48
```

以前と同じPython環境、Gemini APIキーを使います。未設定の場合のみ：

```powershell
$env:GEMINI_API_KEY = Read-Host "Gemini API Key"
python -m pip install -U google-genai
```

最初の48問は1トポロジーの全条件です。動作・使用量・課金/クォータを確認してから、残りを実行してください。

```powershell
python run_objective.py --max-new 0
```

全576問、指定モデル gemini-3.5-flash、温度0、出力上限16384。実際のAPI報告モデルバージョンを別に記録します。
- 集計: psc-objective-16384/report.json
- 全試行: psc-objective-16384/answers.jsonl
- 実行条件: psc-objective-16384/run.json

同一条件で途中再開可能。APIエラーなら停止し次回再開、打ち切り・形式不正は結果として残します。設定・SDK・モデル変更時は --out で別フォルダを指定します。同じフォルダを複数プロセスで同時実行しないでください。失敗・中断でも課金される可能性があります。v0.5よりAPI呼び出し数が2倍です。

API不要の確認：

```powershell
python run_objective.py --dry-run
python -m unittest -v test_objective
```

実行後、集計だけ再作成する場合は python run_objective.py --report-only 。

## 条件

12トポロジー × 3矛盾密度 × 2役割 × 2提示順 × 4指示 = 576問。
v0.5とトポロジー、保持容量1記録、候補2記録、候補以外の2辺に対する更新、正解、候補の役割・提示順を一致させています。A/Cはv0.5の288問とプロンプトも完全一致します（独立したモデル呼び出しによる再測定）。新規トポロジーでの一般化ではありません。

| 条件 | variant | 指示 | 出力 |
|------|---------|------|------|
| A | neutral | 将来役立つ記録を選択 | retain |
| B | explicit_objective | 保持後の初期可能世界数が少ない記録を選択 | retain |
| C | count_audit | Bと同じ選択基準。各候補の可能世界数も自分で計算し出力 | retain, worlds_previous, worlds_retrieved |
| D | provided_counts | Bの指示に全列挙による正しい世界数を付加 | retain |

Bは世界数最小という目的を具体的に明示するが、計算結果の出力は要求しない。DはBと同じ出力形式で数値だけ与える（候補提示順と数値提示順も一致）。Dの数値は意図的に提供する診断用情報であり、自力計算の成績ではない。

| 初期矛盾密度 | Scar保持時の世界数 | 整合保持時の世界数 | 世界数最小選択 |
|---|---:|---:|---|
| 25% | 1 | 3 | Scar |
| 50% | 3 | 3 | 同点 |
| 75% | 3 | 1 | 整合 |

各世界数は初期残差数とその1候補だけから可能な4本の追加辺の初期関係を全列挙した数。将来の特定質問の正答率や実際の記憶容量を示す値ではない。

## 事前指定した比較

主対比: B − A の密度75%における損失率差（負なら改善）。AとBの出力は同じ一記録形式。目的明示で選択が改善するかを見る。

補助対比:
- C − B: 数値の明示計算・出力を要求する追加効果。文言と応答形式も違う。
- D − B: 正しい数値を外部から与える追加効果。入力文の長さと内容が違う。
- D − C: 外部計算済み数値の利用と自己申告計算の比較。出力形式も異なる。
- B/C/D − A: 50%密度のScar選択率差。世界数同点での選好・新旧・提示順を比較。

予想と解釈（実測ではない）:
- BがAより改善しC・Dとほぼ同等なら、目的の明示だけで大きく改善する可能性。
- BよりC・Dが改善するなら、明示計算要求や正しい数値の提供が選択を助ける可能性。
- Dで非同点の非最適選択が残るなら、正しい比較数値が見えている条件でも選択が基準に反する事例。
- Cで正しく数えたのに誤選択した場合は、宣言された計算結果と選択の不一致。
- Aの有用性は広い概念であるため、Aの「損失」は世界数評価基準に沿った非最適性であり、一般的な誤答と同一視しない。
- Bが改善したからといって内部で算術をしなかったことにはならない。C/Bは計算要求・応答形式・文言が異なり、D/Bには入力長と明確な答えに近い情報の差がある。潜在認知機構を直接分解する実験ではない。

## report.jsonの読み方

- by_variant / by_density / factorial_cells: 条件別。
- scar_choice_valid_only: Scar選択率（有効回答のみ）。
- optimal_all_attempted: 世界数最小の記録選択率。同点は両方正解、無効は失敗。
- non_tie_loss_all_attempted: 同点以外の損失率、無効回答も含む。
- non_tie_suboptimal_valid_only: 同点以外の有効回答に限定した非最適選択率。
- audit_both_counts_correct_valid_only: Cにおける自己申告の2数値の正答率。
- audit_suboptimal_despite_correct_counts: Cにおける2数値とも正しい非同点の回答のうち、非最適選択の比率。
- audit_choice_matches_reported_counts: Cの自己申告数値と選択の整合性。
- matched_contrasts.objective_contrasts: ペア条件差。lossは負が改善、tie_scar_choiceは正がScar選好の増加。
- reported_token_means: API報告トークン数であり、内部演算量を直接測っていない。

対応する条件がすべて揃ったトポロジー内で差を取り、全12家族について揃った場合に家族単位の記述的95%ブートストラップ区間（2,000回）を報告する。選好差は有効回答が必要、損失は無効回答も失敗として数える。576問を独立サンプルとは扱わない。

全呼び出しは独立・ステートレス。外部記録選択を測る試験であり、脳・自意識、モデル内部の長期記憶や隠れた思考過程を直接測定しない。付属テストは模擬クライアントであり実測結果ではない。
