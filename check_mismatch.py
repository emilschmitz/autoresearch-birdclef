# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas"]
# ///
import pandas as pd

train_df = pd.read_csv('data/train.csv')
train_classes = set(train_df['primary_label'].unique())

sub_df = pd.read_csv('data/sample_submission.csv')
sub_classes = set(sub_df.columns[1:])

print(f"Number of classes in train.csv: {len(train_classes)}")
print(f"Number of classes in sample_submission.csv: {len(sub_classes)}")

in_train_not_sub = train_classes - sub_classes
in_sub_not_train = sub_classes - train_classes

print(f"Classes in train but not in sub ({len(in_train_not_sub)}):", sorted(list(in_train_not_sub))[:10], "..." if len(in_train_not_sub)>10 else "")
print(f"Classes in sub but not in train ({len(in_sub_not_train)}):", sorted(list(in_sub_not_train))[:10], "..." if len(in_sub_not_train)>10 else "")
