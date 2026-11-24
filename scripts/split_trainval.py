"""
@Fire
https://github.com/fire717

Refactor: @mc-cat-tty

Split an annotation file into train and validation sets.

Eg: python -m scripts.split_trainval --annotations ../datasets/h36m_SCARF/all_scarf_b6_6_a_4_gk_5x5/h36m_anno/gt_poses.json \
        --output_dir ../datasets/h36m_SCARF/all_scarf_b6_6_a_4_gk_5x5/h36m_anno/ \
        --img_path ../datasets/h36m_SCARF/all_scarf_b6_6_a_4_gk_5x5/h36m_SCARF \
        --mode subject --val_subjects S8 --test_subjects S9 S11 --val_stride 10
"""
import os
import sys
import json
from pathlib import Path
import random
from collections import Counter
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter



def read_data(path):
    with open(path, 'r') as f:
        data = json.loads(f.readlines()[0])
    print("total: ", len(data))
    return data


def fix_data(data):
    fixed_data = []
    for d in data:
        if type(d) is dict:
            fixed_data.append(d)
        elif type(d) is list:
            fixed_data.extend(d)
    print('files are concatenating correctly:', len(fixed_data))
    return fixed_data

def pick_by_name(data,name):
    data_out = []
    for d in data:
        if name in d["img_name"]:
            data_out.append(d)
            print(d['img_name'])
    return data_out

def file_exists_check(data, path):
    existing = set(os.listdir(path))  # one directory listing instead of ~1M stat calls
    data_fixed = [d for d in data if d["img_name"] in existing]
    print('files that exist:', len(data_fixed))
    return data_fixed

def filter_out_test_subs(data, test_subs=[]):
    get_subj_name = lambda datapoint: datapoint["img_name"].split('_')[1]

    return list(
        filter(lambda datapoint: get_subj_name(datapoint) not in test_subs, data)
    )

def split(data, val_split=20, mode='ratio', val_subs=None, val_cams=None):
    data_train = []
    data_val = []

    if mode == 'ratio':
        random.shuffle(data)
        val_files_num = int((val_split / 100) * len(data))

        print("Number of validation files", val_files_num)
        print("Percentage of validation files", val_split)

        data_val = data[:val_files_num]
        data_train = data[val_files_num:]

    elif mode == 'subject':

        for d in data:
            sub = d["img_name"].split('_')[1]
            if sub in val_subs:
                data_val.append(d)
            else:
                data_train.append(d)
        random.shuffle(data_val)
        random.shuffle(data_train)

    elif mode == 'camera':

        for d in data:
            if d["img_name"].split('_')[0] in val_cams:
                data_val.append(d)
            else:
                data_train.append(d)
        random.shuffle(data_val)
        random.shuffle(data_train)

    return data_train, data_val

def rename_to_older_nomenclature(data):
    for d in data:
        x = d["img_name"].split('_')
        num = x[-1]
        num = num.lstrip('0')
        x[-1] = num
        d["img_name"] = '_'.join(x)

    return data


def parse_args():
    parser = ArgumentParser(
        description="Split an annotation file into train and validation sets.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--annotations", type=Path, required=True,
                        help="Input annotation JSON (e.g. the merged gt_poses.json of the training subjects).")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Folder where the train and validation JSON files are written.")
    parser.add_argument("--train_name", default="train.json", help="File name of the training split.")
    parser.add_argument("--val_name", default="val.json", help="File name of the validation split.")
    parser.add_argument("--img_path", type=Path, default=None,
                        help="If given, drop annotations whose image does not exist in this folder.")
    parser.add_argument("--mode", choices=["subject", "camera", "ratio"], default="subject",
                        help="Split by subject, by camera, or randomly by frame "
                             "(ratio leaks near-identical consecutive frames into validation, avoid using it for E-H36M dataset).")
    parser.add_argument("--val_subjects", nargs="+", default=["S8"],
                        help="Subjects used for validation in subject mode.")
    parser.add_argument("--test_subjects", nargs="+", default=[],
                    help="Subjects used for test set evaluation (obv not performed during training) that must be held out of train and val sets. Works in all three modalities. Suggested for H3.6m: S9, S11")
    parser.add_argument("--val_cams", nargs="+", default=["cam4"],
                        help="Cameras used for validation in camera mode.")
    parser.add_argument("--val_split", type=float, default=20,
                        help="Percentage of frames used for validation in ratio mode.")
    parser.add_argument("--val_stride", type=int, default=1,
                        help="Keep one validation frame every N (per sequence order), to speed up validation.")
    parser.add_argument("--drop_fields", nargs="*", default=["keypoints_prev"],
                        help="Annotation fields to remove, to shrink the files and dataloader memory.")
    parser.add_argument("--fix_data", action="store_true",
                        help="Flatten annotation files made of nested lists of samples.")
    parser.add_argument("--legacy_names", action="store_true",
                        help="Strip the zero padding from frame numbers (old naming scheme, e.g. _00002 -> _2).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    return parser.parse_args()


def main(args):
    random.seed(args.seed)

    ### Read and pre-process the data
    data = read_data(args.annotations)
    if args.fix_data:
        data = fix_data(data)
    if args.legacy_names:
        rename_to_older_nomenclature(data)
    if args.img_path is not None:
        data = file_exists_check(data, args.img_path)
    for d in data:
        for field in args.drop_fields:
            d.pop(field, None)

    ### Removing the test set subjects from the dataset
    if set(args.test_subjects) & set(args.val_subjects):
        sys.exit("Validation and test subjects overlap, this will results in information leakage/selection bias during the trainig")
    data = filter_out_test_subs(data, test_subs=args.test_subjects)

    #### Splitting the data
    data_train, data_val = split(data, val_split=args.val_split, mode=args.mode,
                                 val_subs=args.val_subjects, val_cams=args.val_cams)

    if args.val_stride > 1:
        # split() shuffles: restore the temporal order (zero-padded frame numbers sort correctly) before striding
        data_val = sorted(data_val, key=lambda d: d["img_name"])[::args.val_stride]
        random.shuffle(data_val)

    for name, split_data in (("train", data_train), ("val", data_val)):
        print(f"  {name} subjects:", dict(sorted(Counter(d["img_name"].split('_')[1] for d in split_data).items())))
    
    print(f"total: {len(data)}, train: {len(data_train)}, val: {len(data_val)}")
    if not data_train or not data_val:
        sys.exit("One of the splits is empty: check --mode and --val_subjects/--val_cams.")

    ### Saving the final data
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_data in ((args.train_name, data_train), (args.val_name, data_val)):
        out_path = args.output_dir / name
        if out_path.exists() and not args.overwrite:
            sys.exit(f"{out_path} already exists, use --overwrite to replace it.")
        with open(out_path, 'w') as f:
            json.dump(split_data, f, ensure_ascii=False)  # single line, as expected by lib/data/data.py
        print(f"Written {out_path}")


if __name__ == "__main__":
    main(parse_args())