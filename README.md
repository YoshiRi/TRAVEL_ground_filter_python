# travel_py

Travel地面分割アルゴリズムの **Pythonリファレンス実装** です。

このリポジトリは、以下を目的とした **実験・デバッグ・可視化向け** 実装を提供します。

- アルゴリズム理解
- パラメータ感度分析
- 失敗ケース調査
- C++ / Rust移植前の高速プロトタイピング

⚠️ 本実装は **本番運用向けではありません**。性能最適化・リアルタイム性は対象外です。

---

## デザイン / デモ（GitHub Pages）

ブラウザで確認できるインタラクティブデモを公開しています。

- **Demo URL:** https://yoshiri.github.io/TRAVEL_ground_filter_python/interactive.html

> README上で示すデモURLは上記を正とします。

---

## 背景

既存のTravel実装はC++中心で実行性能に最適化されていることが多く、次の作業が難しい場合があります。

- ステップ単位のデバッグ
- 中間状態の可視化
- アルゴリズム試行錯誤

このプロジェクトでは、速度よりも **可読性・観測性・改造容易性** を優先しています。

---

## アルゴリズムパイプライン

実装はTravelの標準的な流れを段階的に保っています。

```text
PointCloud Input
↓
Grid Builder
↓
Cell Feature Extraction
↓
Adjacency Construction
↓
Traversal (Ground Propagation)
↓
Point Labeling
↓
Debug / Visualization
```

各ステージをモジュール分割し、責務を明確化しています。

---

## プロジェクト構成

```text
travel_py/
├── src/travel_py/
│   ├── main.py           # パイプライン実行エントリ
│   ├── config.py         # パラメータ・閾値
│   ├── grid.py           # PointCloud → Gridマッピング
│   ├── cell_features.py  # セル特徴量計算
│   ├── adjacency.py      # 隣接関係構築
│   ├── traversal.py      # 地面伝播ロジック（中核）
│   ├── labeling.py       # セル→点ラベル反映
│   ├── debug_viz.py      # 可視化・デバッグ補助
│   └── types.py          # Enum / dataclass
├── pyproject.toml
└── README.md
```

---

## セットアップ（uv）

```bash
uv python install 3.11
uv python pin 3.11
uv venv
source .venv/bin/activate
uv sync
```

開発用Editableインストール:

```bash
uv pip install -e .
```

---

## 実行方法

```bash
python -m travel_py.main --points /path/to/points.npy
```

設定値は `config.py` と `configs/default.yaml` で管理しています。低い障害物を拾う場合は `--config configs/low_obstacle.yaml`（後述）。

---

## 設計方針

- Travelの段階的構造を維持する
- アルゴリズム本体と可視化を分離する
- 純関数と単純なデータ構造を優先する
- 1ファイル1責務を徹底する
- 読みやすく、壊しやすく、作り直しやすくする

---

## 非目標（意図的に未対応）

- ROS統合
- リアルタイム性能
- 並列化
- 抽象基底クラス中心の設計
- プラグインアーキテクチャ

アルゴリズムが安定してから必要に応じて追加します。

---

## 想定ワークフロー

1. Pythonでロジックを実装・調整
2. 中間状態（グリッド、伝播、除外理由）を可視化
3. ロジックとパラメータを安定化
4. 必要に応じてC++ / Rustへ移植

---

## テスト

```bash
# venv
uv sync
source .venv/bin/activate
uv pip install -e .

# test
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
```

```bash
# ランダム点群で試験実行
python tools/make_sample.py
uv run python -m travel_py.main --points sample.npy --viz
```

---

## GitHub Pages向けデータ生成

`src/travel_py/main.py` はPython実行環境が必要なため、GitHub Pages（静的ホスティング）ではそのまま動作しません。  
このリポジトリでは、既存パイプラインの結果を静的JSONとして出力し、ブラウザ側で描画する方式を採用しています。

```bash
# 1) GitHub Pages用データを生成
uv run python tools/export_github_pages.py --points data/sample.npy

# 2) ローカル確認（例: Python標準HTTPサーバ）
python -m http.server 8000
# -> http://localhost:8000/docs/
```

生成物:
- `docs/data/demo_payload.json`: Ground / Non-ground推論結果付き点群
- `docs/index.html`: Plotlyベース静的3Dビューア

### GitHub Actionsで自動デプロイする最小手順

1. CIで `tools/export_github_pages.py` を実行し `docs/data/demo_payload.json` を更新
2. `docs/` をPages公開対象ブランチへデプロイ

`tools/rerun_debug.py` と同じ `travel_py.pipeline.run_pipeline` を使うため、
ローカル可視化とGitHub Pages可視化で同一推論結果を共有できます。

### 公開後の確認先

GitHub Pages有効化後、通常は以下で確認できます。

- `https://<user-or-org>.github.io/<repo-name>/`
- `https://<user-or-org>.github.io/<repo-name>/index.html`

本リポジトリの公開デモURL:

- **https://yoshiri.github.io/TRAVEL_ground_filter_python/interactive.html**

404の場合は **Settings > Pages** の公開ソース設定（`main` / `/docs` など）を確認してください。

---

## 公式 TRAVEL からの乖離と拡張レイヤー管理

本リポジトリでは、**公式 C++ 実装 (`darrenjkt/TRAVEL`) に準拠する地面検知（Layer 1）** と、**実運用向けの到達性検証（Layer 2）および段差・走行可能領域分離（Layer 3）** を意図的に分離して管理しています。

| レイヤー | モジュール | 責務 | 公式 TRAVEL との関係 |
|---|---|---|---|
| **Layer 1: Ground Detection** | `fast.py`, `plane.py`, `graph.py`, `traversal.py` | LPR + PCA 局所平面推定、適応型 LCC、14近傍探索、マルチコンポーネント再探索 | **公式 `tgs.hpp` 準拠**（デフォルト設定） |
| **Layer 2: Reachability Verification** | `reachability.py` (`ReachabilityConfig`) | 再探索で拾った孤立平坦面を `PRIMARY` / `BRIDGED` / `OTHER_LEVEL` に階層分離（双方向平面外挿＋下方重なり除外） | **独自拡張**（`reachability.enabled=True` で明示有効化） |
| **Layer 3: Drivability / Curb Post-Processor** | `drivability.py` (`DrivabilityConfig`) | 確定グラウンド点群に対し、勾配キャンセル付き極座標レイ走査（Polar Ray-Marching）で車道 (`DRIVABLE_ROAD`)・歩道/高台 (`DRIVABLE_ELEVATED`)・縁石帯 (`DRIVABLE_CURB`) を分離 | **独自後処理**（`drivability.enabled=True` で明示有効化。`res.labels` は非破壊） |

- `ReachabilityConfig(enabled=False)` / `DrivabilityConfig(enabled=False)`（デフォルト）では Layer 2 / Layer 3 は一切実行されず、純粋な TRAVEL として動作します。
- `ReachabilityConfig(enabled=True)` を有効にすると、建物のテラス・車の屋根・高架などの高所平坦面（`OTHER_LEVEL`）を安全に除外しつつ、遮蔽・遠方疎点群の先にある同一路面（`BRIDGED`）のみを救済します。
- `DrivabilityConfig(enabled=True)` を有効にすると、Layer 1/2 のグラウンド出力 (`res.labels`) を一切改変せず、`res.drivability_levels` として段差・縁石で区切られた走行可能領域を軽量（約 3.8〜4.0 ms）に追加出力します。

### 低い障害物向けプリセット（`configs/low_obstacle.yaml`）

既定値（公式準拠）の Layer 1 は、高さ 0.2〜0.4 m の低い障害物（横たわったマネキン、落下物）をほぼ GROUND にします。
局所平面を LPR + 0.5 m の帯の点で当てはめるため、障害物の点も当てはめに入って平面が持ち上がり、
点と平面の距離が GROUND 判定のしきい値 0.2 m を下回るためです。プリセットは次の 3 点だけを変えます（既定値は従来と同じ）。

| `AcceptConfig` | 既定 | プリセット | 効果 |
|---|---|---|---|
| `th_seeds` | 0.5 | 0.15 | 平面の当てはめから低い障害物の点を外す |
| `th_dist_from_plane` | 0.2 | 0.1 | 平面から 0.1 m を超える点を NON_GROUND にする（従来はハードコード） |
| `line_eig_ratio` | 0 | 0.01 | 1 本のスキャン線しか入らない遠方 SubCell（点が一直線）で、線に直交する最も鉛直な法線を使う |

- 実車 bag（x2 L4pre 横臥マネキン、PTv3 semseg 可視化点群を入力、マネキンまで 40 m 以内の 36 frame）: マネキン点の NON_GROUND 率 5 m 解像度 5% → 86%、2.5 m（Adaptive + 14 近傍）1% → 78%。PTv3 で平面クラスの点（60 m 以内）を NON_GROUND にした割合は 0.31% → 0.42% / 0.67% → 0.41%。処理時間は変わらない
- `line_eig_ratio` は、64 本線 LiDAR を模した合成平坦路面で、30–40 m の地面の誤判定を 46% → 0.6%（5 m 解像度）に下げる。点が密な実車の結合点群では中立
- 平面からの距離で点を選び直して当てはめ直す反復（GPF 方式）も試したが、0.15 m 以内のマネキン点が当てはめに戻って検知が下がったため採用していない


## 時系列の地面高さ地図（`temporal.py`、自己位置 / odom 補助）

単発 TRAVEL（`run_fast`）の挙動は変えずに、その外側で自己位置（`T_world_base`）を使って地図座標系の 2.5D 地面高さ地図を持ち、
「地図の地面からの高さ」で点を判定します。地図がまだ無い場所は単発 TRAVEL のラベルをそのまま使います。

```python
from travel_py.config import load_config
from travel_py.temporal import TemporalGroundSegmenter

seg = TemporalGroundSegmenter(load_config("configs/low_obstacle.yaml"))   # cfg.temporal で地図パラメータ
for points, T_world_base in stream:
    res = seg.process(points, T_world_base)
    res.labels           # -1/0/1。地図がある所は地図基準、無い所は単発 TRAVEL
    res.oneshot_labels   # 単発 TRAVEL の出力（そのフレームで回した場合）
```

フレーム列（`xyz` と `T` を持つ npz）で試す: `uv run python tools/temporal_sequence.py <frames_dir> --oneshot-interval 5`

| 要素 | 内容 |
|---|---|
| 地図 | 1.0 m セルのリング状（トーラス）配列。自車中心の窓外のセルは毎フレーム消去（`recenter`）するのでメモリ一定・コピー無し |
| 更新 | 単発 TRAVEL の GROUND 点をセルごとに上側刈り込み平均（`trim_above`）。周囲セルへの頑健な局所平面から外れる観測（`neighbor_gate`）と、地図と食い違う観測（`map_gate`、上下対称）は入れない |
| 記憶 | 重みを毎フレーム減衰（`decay=0.85`）。直近数フレームの地図なので、姿勢の不整合が蓄積しない。動いた物体の跡も自然に消える |
| 位置合わせ | フレームごとに地図との差 `c0 + c1*x + c2*y`（高さ・ピッチ・ロール）を近距離の地面点で推定し、ラベル付けだけ補正（地図には戻さない） |
| 判定 | 地図からの高さ > `th_obstacle`（0.1 m + 0.001 m/m × 距離）で NON_GROUND。`max_label_range`（60 m）より遠方は単発 TRAVEL |
| 間引き | `oneshot_interval=k` で単発 TRAVEL を k フレームに 1 回。間のフレームは地図だけで判定し、地図の無い点は粗い近傍平均（`fallback_*`）から 0.5 m 以上高ければ NON_GROUND、それ以外は UNKNOWN |

評価（実車 x2 横臥マネキン bag、PTv3 semseg 可視化点群 約 25 万点/frame、483 frame を連続処理、`configs/low_obstacle.yaml`）:

| 手法 | マネキン NON_GROUND 率（40–80 / 25–40 / 15–25 / 7–15 m） | 路面（PTv3 平面）誤判定（0–20 / 20–40 / 40–60 / 60–80 m） | 時間 中央値 / p90 |
|---|---|---|---|
| 単発 既定値 | 0.14 / 0.03 / 0.03 / 0.06 | 0.10% / 0.46% / 0.18% / 3.42% | 67 / 73 ms |
| 単発 プリセット | 0.80 / 0.78 / 0.78 / 0.86 | 0.21% / 0.98% / 0.31% / 2.99% | 61 / 66 ms |
| 時系列（毎フレーム単発） | 0.81 / 0.76 / 0.75 / 0.86 | 0.20% / 0.91% / 0.27% / 2.99% | 117 / 142 ms |
| 時系列（5 フレームに 1 回） | 0.54 / 0.76 / 0.75 / 0.86 | 0.19% / 0.78% / 0.26% / 0.55% | 49 / 118 ms |

- この静的・平坦な場面では、精度は単発プリセットと同等（マネキン ±3 pt、路面誤判定は同等以下）。地図だけのフレームは約 45 ms（Python/NumPy）で単発 TRAVEL（約 60 ms）と同じ桁なので、平均の速度向上は小さい（5 フレームに 1 回で平均 約 59 ms）。地図処理は配列演算だけなので C++ 化で大きく縮む見込み（未計測）
- 間引くと、地図がまだ無い遠方（40–80 m）は単発を回さないフレームで UNKNOWN になり検知率が下がる
- 試して不採用: 長い記憶（重み上限 20）＋補正済み点群の統合、および「地図より低い観測は受け入れる / 連続で低ければ置き換える」非対称更新は、どちらも地図の基準が数十 cm ドリフトして破綻した。位置合わせを地図に戻さない・上下対称・短い記憶の 3 点で安定した

---

## ライセンス

MIT License（または任意ライセンスを指定）。
