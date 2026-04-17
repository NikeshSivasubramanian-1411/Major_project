#!/bin/bash
echo "===== IDS PROJECT REPRODUCTION ====="

echo "1️⃣ Preprocessing datasets"
python3 scripts/03_preprocess.py

echo "2️⃣ Splitting dataset"
python3 scripts/04_split_dataset.py

echo "3️⃣ Training baseline model"
python3 scripts/05_train_model.py

echo "4️⃣ Training SMOTE-balanced model"
python3 scripts/13_train_model_smote.py

echo "5️⃣ Testing SMOTE model"
python3 scripts/14_test_smote_model.py

echo "6️⃣ Zero-day evaluation"
python3 scripts/16_zero_day_test.py

echo "7️⃣ SHAP explainability"
python3 scripts/07_explain_model.py

echo "8️⃣ LIME explainability"
python3 scripts/08_explain_lime.py

echo "✅ ALL STEPS COMPLETED SUCCESSFULLY"
