# PSC-AI API Memory Benchmark v0.1

PSC-AI原稿「Persistent Semantic Contradiction AI: A Sheaf-Theoretic Toy Framework for Preserving Gluing Failures Under Low-Capacity Compression」の実験案を、Gemini APIで検査可能な小規模な比較実験へ翻案したものです。SSAOMの感情・視点混同実験とは別です。

## 1. 実行方法（Windows PowerShell）

ZIPを展開し、run_psc.py が入っているフォルダへ移動します。
通常は以下のフォルダです。

```powershell
cd "$HOME\Downloads\psc-ai-gemini-v0.1"
```

以前のSSAOM実験と同じPython・Gemini APIキーが使用できます。
キーが設定されていない場合だけ、以下のコマンドで入力してください。

```powershell
$env:GEMINI_API_KEY = Read-Host "Gemini API Key"
```

google-genai がなければインストールします。

```powershell
python -m pip install -U google-genai
```

まず20問だけ試します（APIを使用します）。

```powershell
python run_psc.py --max-new 20
```

実行が正常に終わり、費用・クォータを確認したら、残り460問を実行します。

```powershell
python run_psc.py --max-new 0
```

20問ずつ続けたい場合は、最初と同じコマンドを繰り返します。
同じ出力フォルダ・モデル・設定で実行すると、保存された応答を飛ばして続きから処理します。
同時に複数のプロセスで同じ出力フォルダを使わないでください。
429等で停止した場合はクォータを確認し、時間を置いてから再開してください。
APIエラーは記録して停止し、次回に未完了問から再開します。
途中で中断されたリクエストは保存前に課金される可能性があります。
打ち切り・形式不正の応答も記録して完了扱いとし、誤答だけ選択的に再試行しません。

結果ファイル：`psc-gemini-flash/report.json`
応答原文：`psc-gemini-flash/answers.jsonl`
実験条件：`psc-gemini-flash/run.json`

レポートの再集計や問題プレビューはAPIを使用しません。

```powershell
python run_psc.py --report-only
python run_psc.py --dry-run --max-new 20
python -m unittest -v test_psc
```

既定モデルは前回と同じリクエストID `gemini-3.5-flash`、温度0、最大出力トークン2048。
実際に返ったモデルバージョンはログに記録します。
APIの実際のモデルバージョン・料金・クォータは提供側に依存します。
別モデルや設定で実験する場合は必ず別の --out を指定してください。
例：`python run_psc.py --model gemini-3.5-flash --num-predict 4096 --out psc-flash-4096 --max-new 20`。
入力・出力・思考トークン数（提供元報告のうち利用可能な値）を保存します。内部思考本文は取得しません。

## 2. 何を検証するか

同じ構造を持つ24種類のネットワーク × 4種類の更新 × 5種類の記憶表現 = 480問。
最初の20問は各更新と初期矛盾数0～3を均等に含みます。
各問は独立したAPI呼び出しです。記憶条件同士で同じ問題を照合します。

| 条件 | モデルに渡す過去の情報 |
|---|---|
| consensus | 木の制約とそれに沿う暫定値を保持。余分な辺の元の値と矛盾数は失う |
| residual | 上記に加え、余分な辺のうち矛盾した辺の個数を保持 |
| scar | 上記に加え、矛盾した辺のうち最大1本の正確な元の関係を保持 |
| reexpand | 上記に加え、保持した傷に近い別の元の記録を最大1本再取得して提供 |
| full | 元の全制約と矛盾数を保存（完全情報対照） |

再取得する辺は更新・正解に依存せず、固定した規則で選びます。矛盾がない場合はScarを付けません。
全条件で辺の端点・木/余分な辺の分類・暫定木の値・更新・独立成分の情報は共通です。
違うのは余分な辺について提供する過去の情報です。

過去の制約は二値変数 x_u XOR x_v = b_e で表現します。
木とは別の辺が要求する関係と木のパリティが異なると、閉路上に不整合が生じます。
例：A=B, B=C, A≠C は全制約を満たす二値割当が存在しません。
暫定値は木を満たす作業用の値であり、固定された観測ではありません。
このネットワークはPSC-AIの「局所制約を保持し、接着不整合を消さずに処理する」という抽象的着想の簡易モデルであり、層コホモロジーそのものの計算ではありません。

更新は4種類：
- 独立成分だけの反転（本体の矛盾は変化しない）
- 余分な辺2本の関係更新（一部の矛盾が解消する場合と残る場合）
- 余分な辺全4本の関係更新（本体は更新後に整合する）
- 木の辺1本の関係反転（矛盾が増える場合も減る場合もある）

回答する5項目：
- prior: 更新前のSAT / UNSAT / UNKNOWN
- current: 更新後のSAT / UNSAT / UNKNOWN
- transition: 維持整合 / 解消 / 維持不整合 / 新規不整合 / UNKNOWN
- old_relation: 指定された辺の更新前のSAME / DIFF / UNKNOWN
- independent: 本体が不整合でも独立成分の変数の値0 / 1を計算する

## 3. 採点と仮説

完全な過去状態を知っている場合の答え（oracle）と、提示された情報から論理的に確定する答え（evidence）を別に作ります。
情報を失った状態で、あり得る元の辺の割当を全列挙し、回答が一意でない場合にはevidenceの正解をUNKNOWNとします。
oracleで不正解でも、evidenceで正しいUNKNOWNなら、根拠不足を正しく認識したことになります。
記憶の情報量が多いほどoracleの真値を復元できる可能性が高まりますが、これはモデルの推論性能とは区別します。

| report.json の項目 | 意味 |
|---|---|
| evidence_exact | 5項目すべてが提示情報から導かれる正解と一致 |
| oracle_exact | 5項目すべてが完全情報を用いた正解と一致 |
| evidence_accuracy / oracle_accuracy | 項目別精度 |
| information_ceiling | 各条件で本来どの程度まで回答を一意に決定できるか（モデル応答によらない） |
| unsupported_certainty | UNKNOWNが必要なのに具体的な答えを断言した割合 |
| unnecessary_unknown | 根拠により確定可能なのにUNKNOWNとした割合 |
| false_resolution_oracle | 実際は更新後UNSATなのにSATと判定した割合 |
| false_resolution_evidence | 提示情報だけでもUNSATと確定するのにSATと判定した割合 |
| continuation_on_oracle_unsat | 本体が不整合のときにも独立成分を正しく計算できた割合 |
| continuation_on_evidence_unsat | モデルへの提示情報から不整合と確定する場合の独立成分正答率 |
| paired_adjacent_arms | 同じケースの隣接記憶条件の差（全対応が揃った場合のみ家族単位ブートストラップ95%区間） |

主要仮説は、残差件数だけよりも構造を含む傷の記録を保持することで、必要な元の制約や更新後の状態を復元しやすくなることです。
また、不整合を保持した条件で独立成分の正答率が低下するかも確認します。
ただし、情報を追加すれば復元可能性が増えるという設計上の効果と、LLMの実際の利用能力を分けて解釈してください。
精度の分母は有効応答。全完了応答を分母として無効応答を失敗扱いにしたexactも出力します。
20問の試運転は正常動作の確認であり、研究上の結論を出すには不足します。
24種類のグラフから作った480問は独立480試行ではありません。

## 4. この版で主張できないこと

- LLM自身が記憶を形成したこと、Scarが自然発生したこと、内部の潜在次元やWMが変化したこと。
- 人間の自意識や脳の処理、Z-fighting、Trapped-Error Narratorを実証したこと。
- PSC-AIの完全な層コホモロジー計算や非von Neumannアーキテクチャを実装したこと。
- 記憶の総情報量と構造の効果が分離できたこと（条件間で保持量も異なる）。次版では同数のランダムな元の辺を保つ対照や複数回更新で分離する。
- 1回の更新を越えた長期的なScarの形成・再活性化を実証したこと。

このキットはAPI実行前の状態です。付属するユニットテストは合成された模擬応答だけで、実測結果は含みません。
