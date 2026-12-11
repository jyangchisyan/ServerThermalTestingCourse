# 簡化伺服器散熱異常偵測器

這是從零開始的深度學習實作課程，目前進行到第九課：神經網路。仍然只使用 Python 標準函式庫，從手寫規則、評估指標、1-NN，一路走到能用反向傳遞自己學習的小型神經網路。

## 執行

```bash
# 比較四版規則
python3 run_time.py

# 逐段升溫速度練習
python3 exercise_adjacent.py

# 觀察 Accuracy 陷阱
python3 accuracy_trap.py

# 評估第四版偵測器
python3 evaluate_detector.py

# 特徵提取與訓練/測試切分
python3 feature_practice.py

# 距離、正規化與第一個 1-NN 分類器
python3 nearest_neighbor_practice.py

# 新增樣本、未見案例與平手處理
python3 improve_1nn.py

# 棄答評估與人工複查前後比較
python3 prediction_status.py

# 人工誤判與異常三種結果
python3 review_error_practice.py

# 感知器：加權計分、學習規則與未見資料評估
python3 perceptron_practice.py

# 邏輯迴歸：機率、損失、梯度下降與信心棄答
python3 logistic_practice.py

# 神經網路：直線分不開的資料、隱藏層與反向傳遞
python3 neural_network_practice.py
```

## 檔案導覽

- `cooling_data.py`：產生資料與保存測試情境。
- `cooling_detectors.py`：四版異常偵測規則。
- `evaluation.py`：共用的混淆矩陣與評估指標函式。
- `feature_engineering.py`：特徵提取、樣本建立與資料切分。
- `nearest_neighbor.py`：曼哈頓距離、特徵正規化與 1-NN 分類器。
- `run_time.py`：執行所有情境並比較結果。
- `exercise_adjacent.py`：逐段升溫速度練習的完成版本。
- `accuracy_trap.py`：示範 90% Accuracy 仍可能漏掉全部異常。
- `evaluate_detector.py`：用標籤、混淆矩陣及指標評估第四版。
- `feature_practice.py`：從原始資料建立帶標籤樣本並切分資料。
- `nearest_neighbor_practice.py`：1-NN 的分階段實作與失敗案例。
- `improve_1nn.py`：新增正常樣本、測試未見案例及處理距離平手。
- `decision_evaluation.py`：包含棄答的覆蓋率、正確率與異常偵測率。
- `decision_reporting.py`：共用評估結果顯示格式。
- `manual_review.py`：建立待複查清單並回填人工判斷。
- `prediction_status.py`：比較模型原始結果與人工複查後結果。
- `review_error_practice.py`：比較人工誤判及成功抓到、漏報、棄答三種結果。
- `perceptron.py`：感知器的加權分數、預測、學習規則與訓練迴圈。
- `perceptron_practice.py`：感知器四個階段的示範，並與第四版規則比較。
- `course_samples.py`：第七課起共用的訓練樣本與未見測試情境，包含第九課的兩特徵資料。
- `logistic_regression.py`：sigmoid、損失函數、梯度下降訓練與棄答預測。
- `logistic_practice.py`：邏輯迴歸六個階段的示範，並與感知器比較。
- `neural_network.py`：一層隱藏層的神經網路，包含前向傳遞與反向傳遞。
- `neural_network_practice.py`：文字地圖、手動網路、訓練網路與隨機起點比較。
- `notes/01-data-and-python.md`：資料格式與 Python 基礎。
- `notes/02-detection-rules.md`：四版規則與改良原因。
- `notes/03-errors-and-lessons.md`：實作中遇到的錯誤與重點。
- `notes/04-labels-and-evaluation.md`：標籤、預測與正確率。
- `notes/05-confusion-matrix-and-metrics.md`：TP、TN、FP、FN 與三個指標。
- `notes/06-unseen-data.md`：未見資料、泛化與目前規則的缺陷。
- `notes/07-feature-engineering.md`：原始資料、特徵向量與訓練樣本。
- `notes/08-train-test-split.md`：打亂、亂數種子與訓練/測試切分。
- `notes/09-distance-and-nearest-neighbor.md`：距離與最近鄰概念。
- `notes/10-feature-scaling.md`：不同特徵尺度造成的偏差。
- `notes/11-first-1nn-classifier.md`：第一個分類器與訓練資料覆蓋。
- [新增樣本與未見案例](notes/12-new-samples-and-generalization.md)：已見資料與泛化的差別。
- [距離平手與順序偏差](notes/13-distance-ties.md)：相同距離為何會受排列順序影響。
- [用 None 處理平手](notes/14-tie-aware-1nn.md)：集合、浮點數比較與無法判定。
- [預測狀態與判定覆蓋率](notes/15-prediction-status-and-coverage.md)：區分正常、異常與棄答。
- [已判定正確率與邊界情況](notes/16-selective-accuracy.md)：不同分母、空資料與除以零。
- [評估函式與 1-NN 整合](notes/17-evaluate-decisions.md)：長度檢查、例外處理與完整範例。
- [感知器就是加權計分](notes/18-perceptron-weighted-score.md)：權重、偏差與決策邊界。
- [感知器如何從錯誤中學習](notes/19-perceptron-learning-rule.md)：學習規則、收斂與未見資料。
- [邏輯迴歸的機率與損失](notes/20-logistic-probability-and-loss.md)：sigmoid、log 損失與數值細節。
- [訓練邏輯迴歸與模型信心](notes/21-logistic-training-and-confidence.md)：梯度下降、未見資料與過度自信。
- [一條直線不夠用](notes/22-why-neural-networks.md)：風扇暴衝、XOR 問題與隱藏層。
- [反向傳遞](notes/23-backpropagation.md)：責任分配、隨機起點、局部最小值與沒有資料的區域。
- `exercises/01-adjacent-windows.md`：逐段檢查相鄰資料的練習。
- `exercises/02-perceptron-new-sample.md`：新增樣本後重新訓練感知器，不先提供答案。
- `exercises/03-logistic-threshold.md`：調整邏輯迴歸門檻，觀察誤報與漏報的取捨。
- `exercises/04-neural-network-cool-down.md`：加入降溫資料，觀察隱藏神經元數量與隨機起點的影響。

## 目前結論

單看溫度容易誤報；只比較頭尾又可能漏掉中途尖峰。第四版能抓到中途暴升，但在「風扇稍慢後追上」的新資料上仍會誤報。這正是後續需要更多資料、特徵與機器學習方法的原因。

感知器從資料中自己學到「升溫快可疑、風扇加速較正常」，修好了這個誤報；但它也因為訓練資料缺少「風扇全速仍過熱」而產生漏報。模型的能力受限於訓練資料的覆蓋範圍。

邏輯迴歸改用機率表達信心，但同樣漏掉這個案例；訓練越久，它越有把握地答錯。模型的機率是自己的信心，不等於真正答對的機率。

當異常分布在正常資料的兩側（溫度升而風扇不動、風扇暴衝而溫度不變），一條直線無法分開，邏輯迴歸只答對 7 / 16。一層隱藏層的神經網路能組合多條直線解決這個問題，但在沒有訓練資料的區域，它的判斷仍然不可靠。
