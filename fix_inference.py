import re

def fix_script(filepath):
    with open(filepath, 'r') as f:
        content = f.read()
    
    # We will replace the inference mapping part
    replacement = """
    train_csv_path = data_dir / "train.csv"
    if not train_csv_path.exists():
        train_csv_path = Path("data/train.csv")
    train_df = pd.read_csv(train_csv_path)
    train_classes = sorted(train_df["primary_label"].unique())
    train_class_to_idx = {c: i for i, c in enumerate(train_classes)}

    results = []
    print("Processing test audio segments...")
"""
    
    content = re.sub(r'    results = \[\]\n    print\("Processing test audio segments..."\)', replacement, content)
    
    # And replace the assigning logic in both single and ensemble
    if 'use_old_mapping' in content:
        # single model script
        replace_prob = """
                prob_row = {'row_id': row_id}
                for c in classes:
                    if c in train_class_to_idx:
                        prob_row[c] = float(probs[train_class_to_idx[c]])
                    else:
                        prob_row[c] = 0.0
                results.append(prob_row)
"""
        content = re.sub(r'                prob_row = \{\'row_id\': row_id\}.*?results\.append\(prob_row\)', replace_prob, content, flags=re.DOTALL)
    else:
        # ensemble model script
        replace_prob = """
                prob_row = {'row_id': row_id}
                for c in classes:
                    if c in train_class_to_idx:
                        prob_row[c] = float(avg_probs[train_class_to_idx[c]])
                    else:
                        prob_row[c] = 0.0
                results.append(prob_row)
"""
        content = re.sub(r'                prob_row = \{\'row_id\': row_id\}\n                for c in classes:\n                    prob_row\[c\] = float\(avg_probs\[class_to_idx\[c\]\]\)\n                results\.append\(prob_row\)', replace_prob, content)

    with open(filepath, 'w') as f:
        f.write(content)

fix_script("submission_inference.py")
fix_script("submit_ensemble.py")
