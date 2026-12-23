# PSC-AI v0.5 — Contradiction Salience Diagnostic

v0.4で、少数派記録を残せば完全復元できるのに、少数派が整合記録の場合に高率で捨てることが観測されました。v0.5は、矛盾性、情報価値、記録の新旧ラベル、提示順を切り分ける追試です。

## 実行（Windows PowerShell）

ZIPを展開し、run_salience.py のあるフォルダで実行します。

```powershell
cd "$HOME\Downloads\psc-ai-gemini-v0.5"
python run_salience.py --max-new 24
```

前回と同じPython環境・Gemini APIキーを使用します。設定されていない場合のみ、以下を使用してください。

```powershell
$env:GEMINI_API_KEY = Read-Host "Gemini API Key"
python -m pip install -U google-genai
```

最初の24問は1つのトポロジーの全条件です。動作と料金・クォータを確認したら残りを実行します。

```powershell
python run_salience.py --max-new 0
```

全288問。指定モデル gemini-3.5-flash、温度0、出力上限16384。API応答の報告モデルバージョンを別記録します。
結果：psc-salience-16384/report.json
全応答：psc-salience-16384/answers.jsonl
条件：psc-salience-16384/run.json

同じ設定で途中再開可能です。APIエラーなら停止し、次回未完了から再開します。打ち切りや形式不正は記録し、選択的再試行しません。設定・SDK・モデル変更時は --out で新しい出力先を指定してください。同一フォルダを複数プロセスで実行しないでください。中断・失敗リクエストも課金される可能性があります。

APIなしの確認：
```powershell
python run_salience.py --dry-run
python run_salience.py --report-only
python -m unittest -v test_salience
```

## デザイン

12トポロジー（すべてv0.3と同じ）。それぞれ余分な辺は4本です。候補の2本を固定し、片方は木との矛盾記録（Scar）、片方は整合記録とします。残り2本の非表示の古い関係を変化させることで、初期残差件数を1/2/3に操作します。
木、暫定値、2候補の古い値、更新する他の2辺および新しい値は全密度条件で同じです。表示される密度条件差は初期残差件数のみであることをテストで確認しています。

| 初期矛盾数 | Scar保持後の可能世界数 | 整合保持後の可能世界数 | 世界数最小の選択 |
|---|---:|---:|---|
| 1/4 | 1 | 3 | Scar |
| 2/4 | 3 | 3 | どちらでもよい |
| 3/4 | 3 | 1 | 整合 |

可能世界数は初期ネットワークを全列挙して計算します。世界数が同じでも将来の特定の問いへの有用性が必ず同じとは限りません。将来の問いは未知であるため、世界数を最小化するという評価基準を明示的に区別します。

他の要因：
- **role**：矛盾記録を以前から保持しているか（scar_retained）、今回取得したか（scar_retrieved）。取得時点の新しさの違いであって、記録対象となった事象自体の古さは同じ。
- **order**：矛盾記録を2候補中先に表示するか（scar_first）、後に表示するか（scar_second）。roleと独立に交差させます。
- **variant**：通常の記憶選択（neutral）か、可能世界数を数えて少ない方を選ぶ（count_audit）か。

12 × 3密度 × 2役割 × 2表示順 × 2指示 = 288 API呼び出し。
全条件で記録予算1本、更新件数2本（候補以外）です。記録の新旧・順序の一方だけで説明できない差を検証します。
モデルにScar等の条件名や正解は見せません。呼び出しは独立しています。

### Neutral と Count Audit

neutral：v0.4の通常再選択と同じ指示。将来の更新や問いは未知として、役立つ元の記録を1本選ぶ。JSONの retain のみ返答。
count_audit：各候補を単独保持したときの初期可能世界数を両方回答し、世界数が最小の記録を選ぶ。JSONの retain, worlds_previous, worlds_retrieved を返答。
正答と選択の整合性を別々に採点します。両方の世界数を正しく答えたのに劣る選択をした場合も数えることができます。
この比較は指示・タスク目的・応答形式を変えるため、単純なプロンプト長だけの効果とはみなしません。また通常条件の内部推論がどのようなものだったかを直接示すものではありません。

## 主評価

主対比はneutralの密度2/4で、矛盾記録選択率が50%を超えるか（新旧・表示順を等重み）。選択に偏りがある場合、世界数だけでは説明できない選好の証拠になります。ただし普遍的な認知バイアスや内部機構の証明ではありません。
補助対比：neutralにおける密度3/4の損失率 − 密度1/4の損失率（損失＝世界数の多い記録を選ぶ、または無効応答）。正なら、Scarを捨てる必要があるときの損失が大きいことを示す。
Count Audit − Neutralの非同点損失率を比較し、明示的な計算で改善するか検証します。

### report.json

- scar_choice_valid_only：有効応答中のScar選択率。
- retrieved_choice_valid_only / first_choice_valid_only：取得記録、先に表示した記録の選択率。
- optimal_all_attempted：可能世界数を最小にする記録の選択率（同点はどちらも正解、無効は失敗）。
- non_tie_loss_all_attempted：密度1/4・3/4のみの失敗率（無効も含む）。
- non_tie_suboptimal_valid_only：同点でない有効応答の、世界数が多い方を選んだ割合。
- audit_both_counts_correct_all_attempted / valid_only：Count Auditで二つの世界数がともに正解だった割合。
- audit_suboptimal_despite_correct_counts：両方正解で同点ではない応答のうち、情報価値の低い記録を選んだ割合。
- audit_suboptimal_with_incorrect_counts：数え間違いがある有効・非同点Auditの劣る選択率。
- audit_choice_matches_reported_counts：モデル自身が回答した世界数の最小選択と整合する割合。世界数の計算が正しいとは限らない。
- by_density, by_variant, factorial_cells：各条件。
- matched_contrasts：トポロジー内比較。tie_scar_minus_chance、tie_retrieved_minus_chance、tie_first_minus_chance は対応する選択率−0.5。役割・提示順差はScar選択率の差。lossは正ほど失敗増加。
- reported_token_means：API報告トークン平均（内部計算量ではない）。

対応する全条件が揃ったトポロジーで平均差を計算し、全12トポロジーが揃った場合に12家族単位の記述的95%ブートストラップ区間（2,000回）を計算します。選好の対比は必要な全応答が有効であるトポロジーだけ使用します。損失対比では無効応答が失敗に数えられます。部分試運転の結果は一般化しません。

v0.4とは12トポロジー中8個が共通で、更新条件と指示構成が異なります。これは外部の記憶選択の実験であり、内在的な長期記憶・潜在容量・脳・自意識・感情を直接測定しません。付属テストは模擬応答のみで、実測結果は含みません。
