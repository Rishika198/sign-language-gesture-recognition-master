"""
prepare_data.py
Extracts videos from lsa64_cut.zip and arranges them into train_videos and test_videos folders.
"""
import os
import zipfile
import argparse

LSA64_SIGNS = {
    '001': 'Opaque', '002': 'Red', '003': 'Green', '004': 'Yellow', '005': 'Bright',
    '006': 'Light-blue', '007': 'Colors', '008': 'Pink', '009': 'Women', '010': 'Enemy',
    '011': 'Son', '012': 'Man', '013': 'Away', '014': 'Born', '015': 'Learn',
    '016': 'Call', '017': 'Skimmer', '018': 'Bitter', '019': 'Sweet-milk', '020': 'Milk',
    '021': 'Water', '022': 'Food', '023': 'Post', '024': 'Argentina', '025': 'Appliance',
    '026': 'Bat', '027': 'Thanks', '028': 'Wire', '029': 'Hungry', '030': 'Dance',
    '031': 'Catch', '032': 'Map', '033': 'Breakfast', '034': 'Photo', '035': 'Bark',
    '036': 'Buy', '037': 'Ship', '038': 'None', '039': 'Name', '040': 'Patience',
    '041': 'Perfume', '042': 'Deaf', '043': 'Trap', '044': 'Rice', '045': 'Barbecue',
    '046': 'Candy', '047': 'Chewing-gum', '048': 'Spaghetti', '049': 'Yogurt', '050': 'Accept',
    '051': 'Fault', '052': 'Find', '053': 'Appear', '054': 'To-land', '055': 'Give',
    '056': 'Mock', '057': 'Help', '058': 'Run', '059': 'Shoot', '060': 'Write',
    '061': 'Music', '062': 'Tea', '063': 'Coin', '064': 'Where'
}

NAME_TO_ID = {v.lower(): k for k, v in LSA64_SIGNS.items()}


def prepare_dataset(zip_path, train_dir='train_videos', test_dir='test_videos',
                    target_classes=('Accept', 'Appear', 'Argentina', 'Away'),
                    train_per_class=8, test_per_class=2):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Dataset zip not found at: {zip_path}")

    print(f"Opening dataset archive: {zip_path}")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as z:
        all_files = [f for f in z.namelist() if f.endswith('.mp4')]
        print(f"Total video files in archive: {len(all_files)}")

        labels_list = []

        for class_name in target_classes:
            class_key = class_name.strip().lower()
            if class_key not in NAME_TO_ID:
                print(f"Warning: Class '{class_name}' not found in LSA64 mapping. Skipping.")
                continue

            sign_id = NAME_TO_ID[class_key]
            canonical_name = LSA64_SIGNS[sign_id]
            labels_list.append(canonical_name)

            class_files = [f for f in all_files if f.split('/')[-1].startswith(f"{sign_id}_")]
            class_files.sort()

            total_needed = train_per_class + test_per_class
            selected_files = class_files[:total_needed]

            train_files = selected_files[:train_per_class]
            test_files = selected_files[train_per_class:total_needed]

            # Extract train files
            c_train_dir = os.path.join(train_dir, canonical_name)
            os.makedirs(c_train_dir, exist_ok=True)
            for f in train_files:
                filename = os.path.basename(f)
                dest = os.path.join(c_train_dir, filename)
                if not os.path.exists(dest):
                    with open(dest, 'wb') as out_f:
                        out_f.write(z.read(f))

            # Extract test files
            c_test_dir = os.path.join(test_dir, canonical_name)
            os.makedirs(c_test_dir, exist_ok=True)
            for f in test_files:
                filename = os.path.basename(f)
                dest = os.path.join(c_test_dir, filename)
                if not os.path.exists(dest):
                    with open(dest, 'wb') as out_f:
                        out_f.write(z.read(f))

            print(f"Class '{canonical_name}' (ID {sign_id}): {len(train_files)} train videos, {len(test_files)} test videos.")

        # Write retrained_labels.txt
        with open('retrained_labels.txt', 'w') as f:
            for l in labels_list:
                f.write(f"{l}\n")
        print(f"Saved {len(labels_list)} classes to retrained_labels.txt: {labels_list}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract sample dataset from lsa64_cut.zip")
    parser.add_argument('--zip_path', default='lsa64_cut.zip', help="Path to lsa64_cut.zip")
    parser.add_argument('--classes', nargs='+', default=['Accept', 'Appear', 'Argentina', 'Away'],
                        help="Classes to extract")
    parser.add_argument('--train_count', type=int, default=8, help="Train videos per class")
    parser.add_argument('--test_count', type=int, default=2, help="Test videos per class")
    args = parser.parse_args()

    prepare_dataset(args.zip_path, target_classes=args.classes,
                    train_per_class=args.train_count, test_per_class=args.test_count)
