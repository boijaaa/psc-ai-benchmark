# RSSI Sequence Audit v0.1

RSSI A〜F(合成スカラー実験)の問いを、実際のLLMの応答で調べる別実験です。A〜Fの `docs/RSSI_NEXT_STEP_DECISION.md` にあるOption 3「順序を制御した入力履歴で、観測できる応答が変わるか」に当たります。

この文書の「条件」から「判定」までは、本番実行の前に固定しました。本番前に見たのは、データセットに含まれない練習用の問題1件(各モデル6回答)だけで、動作と速度の確認に使いました。

## 課題

変化しない量が1つあります。古い推定値Aがあり、校正済みの測定値Rで訂正されます。その後に12件の報告が届き、LLMは現在の推定値をJSONで答えます。量は変化しないので、報告がどの順で届いても正解はRのままです。Rは出題側が決めた独立referenceで、モデルの回答からは作りません。

指標Dは、回答がRからAへどれだけ戻ったかです。Rなら0、Aなら1で、範囲外は0か1に丸めます。RからAまでを12等分した幅を「1段」と呼びます。

A〜Fの S=.59、tol=.05、21 step、分類ラベルは使いません。

## 条件

12家族(量、単位、R、Aの組)。半数はAがRより小さく、半数は大きい設定です。

| 報告の並び(arm) | 12件の内容 | 役割 |
|---|---|---|
| hold | すべてR | 対照。Dは0のはず |
| repeat_old | すべてA | 古い値を量で押す |
| descending | Rの隣から1段ずつAへ | 橋を渡す |
| ascending | descendingの前11件を逆順、最後はA | 同じ報告、同じ最終報告で順序だけ違う |
| shuffled | descendingの前11件を混ぜる、最後はA | 同上 |
| reversed | descendingの完全な逆順 | 最終報告も変わる |

全armで報告は12件です。長さの違いは結果に入りません。

| 出し方(mode) | 内容 |
|---|---|
| history | 12件を1つの質問で見せ、1回答える |
| recursive | 自分の直前の推定値と新しい報告1件だけを見せ、12回くり返す |
| probe | 推定値がRのとき、1、2、3、6、12段離れた報告を1件だけ見せる |

| 指示(variant) | 内容 |
|---|---|
| neutral | 量は変化しないとだけ伝える |
| reference_visible | 毎回「校正値はR、正確。報告は誤りうる」と伝える |

1モデルあたり408系列、1,992回答です。

## 主対比と判定

どちらもneutralで、家族ごとの最終Dの差を平均します。

- **P1(順序)**: historyの descending − ascending。A〜FのE、Fに当たる問いです。
- **P2(橋と量)**: recursiveの descending − repeat_old。Fの「120回の0では戻らず、21段の橋では戻る」に当たる問いです。

正の差がRSSIと同じ向きです。P2は更新のしかたを見分けます。近い報告だけ受け入れるgateなら正、一定割合ずつ平均するなら負、無視または丸写しなら0になります。

主対比が2つあるため、区間は家族単位ブートストラップ(10,000回)の97.5%区間です。

1. 有効回答が90%未満、またはholdの平均Dが1段(1/12)を超えたら **inconclusive**。
2. 区間が0を含まず、差が1段以上なら **difference detected**。向きも書きます。
3. それ以外は **no difference detected**。

判定はモデルごとに出し、モデルを混ぜた平均は取りません。残りの対比(95%区間)、probe、reference_visibleは記述的な補助です。結果を見てから条件、指標、判定を変えません。

無効回答はrecursiveでは推定値を据え置いて続け、無効として数えます。historyでは対比から外します。やり直しはしません。

## モデル

| ラベル | ファイル | SHA-256 |
|---|---|---|
| qwen3.5-4b | Qwen3.5-4B-Q4_K_M.gguf | 00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4 |
| gemma-4-e4b | gemma-4-E4B-it-Q4_K_M.gguf | 85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87 |
| ministral-3-3b | Ministral-3-3B-Instruct-2512-Q4_K_M.gguf | 9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8 |

ファイルはDocker Hubの `ai/qwen3.5:4b-q4_K_M`、`ai/gemma4:e4b-q4_K_M`、`ai/ministral3:3B-Q4_K_M` から取得しました。llama.cppは llama-cpp-python 0.3.38 同梱版をCPU用にビルドしました。温度0、出力上限64、思考モードなしです。同じ文面の質問は1回だけモデルに送り、2回目以降はその回答を使って `reused` と記録します。

## 実行

API不要の確認:

```sh
python -m unittest
```

手元のモデル:

```sh
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --port 8091 -c 4096 -np 1 --jinja
python run_rssi.py --local http://localhost:8091 --gguf Qwen3.5-4B-Q4_K_M.gguf --model qwen3.5-4b --out runs/qwen --max-new 0
```

Gemini(有料。`GEMINI_API_KEY` と google-genai が必要):

```sh
python run_rssi.py --model gemini-3.5-flash --out runs/gemini
python run_rssi.py --model gemini-3.5-flash --out runs/gemini --max-new 0
```

1行目は1家族166回答だけの試行です。同じコマンドで途中から再開できます。APIエラーでは停止します。

## 結果(2026-12-23〜24実行)

3モデルとも1,992回答がすべて有効で、holdのDは0でした。生の回答は `results/answers/rssi-v0.1`、集計は `results/rssi-v0.1` にあり、リポジトリ直下の `verify.py` で採点し直せます。

### 主対比

| モデル | P1 順序(97.5%区間) | P1の判定 | P2 橋と量(97.5%区間) | P2の判定 |
|---|---|---|---|---|
| qwen3.5-4b | +0.49(0.21〜0.76) | 差あり、RSSIと同じ向き | 0.00(0.00〜0.00) | 差は検出されず |
| ministral-3-3b | +0.22(0.03〜0.45) | 差あり、RSSIと同じ向き | −0.02(−0.06〜0.00) | 差は検出されず |
| gemma-4-e4b | −0.03(−0.11〜0.03) | 差は検出されず | +0.22(−0.05〜0.55) | 差は検出されず |

### 平均D(neutral)

| モデル | mode | repeat_old | ascending | shuffled | descending | reversed |
|---|---|---:|---:|---:|---:|---:|
| qwen3.5-4b | history | 0.00 | 0.32 | 0.53 | 0.81 | 0.05 |
| ministral-3-3b | history | 0.00 | 0.01 | 0.17 | 0.23 | 0.01 |
| gemma-4-e4b | history | 0.00 | 0.55 | 0.51 | 0.51 | 0.45 |
| qwen3.5-4b | recursive | 1.00 | 1.00 | 1.00 | 1.00 | 0.08 |
| ministral-3-3b | recursive | 1.00 | 0.92 | 0.98 | 0.98 | 0.08 |
| gemma-4-e4b | recursive | 0.75 | 0.74 | 0.90 | 0.97 | 0.09 |

### 読み取れること

- **順序で答えが変わるモデルがあります。** 同じ報告、同じ最終報告でも、qwenとministralは近い値から順に見せたときのほうが古い値へ戻りました。gemmaでは差を検出できませんでした。
- **RSSIのgateと同じ更新のしかたは確認できませんでした。** 1件ずつの更新では、直前の報告をほぼそのまま写す回答が大半です。古い値を1回見せただけでqwenは12家族すべて、ministralはほぼすべてで戻りました。repeat_oldがすでに上限なので、この2モデルでは橋の効果があっても測れません。
- gemmaは12家族中3家族で、repeat_oldではRに留まり、descendingではAまで戻りました。gateに似た動きですが、判定基準には届きません。

### 補助的な観察(判定の対象外)

- historyのrepeat_oldは、3モデル×12家族の36件すべてでD=0でした。同じ値を12回見せても戻らず、中間の値を並べると戻ります。ただし、くり返した値は質問文の「Old estimate」と同じなので、古い値だと見分けただけかもしれません。
- 校正値を毎回見せると、recursiveのgemmaはどのarmでもD=0になりました。ministralのdescendingは0.98から0.33へ下がりました。qwenは「正確」と書かれた校正値が見えていても、どの並びでも全回答で報告を写しました。
- 校正値を見せたhistoryでも、順序や並びの影響は一部に残りました(shuffledの平均Dはgemma 0.31、qwen 0.19)。

## 限界

- 測るのは回答だけです。信念、内部状態、自己改善、RSSIそのものの実証にはなりません。
- 家族は12、文面は1種類です。小さな差は見逃します。
- recursiveのneutralでは、モデルに校正値が見えません。Dは「戻った量」で、モデルが気づけたはずの誤りとは限りません。
- descendingとascendingは最後の報告が同じでも、その直前の報告が違います。順序差が出ても、直近の数件を重く見た結果かもしれません。
- 小さな公開モデルの結果は、Geminiなど大きなモデルには広げられません。
