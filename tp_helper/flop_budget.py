from tp_helper import get_adapters_path
import pandas as pd

removals = {
    "2": [303, 457, 578, 690, 813, 846],
    "4": [268, 331, 338, 342, 511, 522, 532, 534, 644, 649, 796, 839, 875],
    "8": [170, 227, 310, 320, 345, 356, 383, 420, 462, 487, 505, 552, 565, 578, 634, 638, 641, 645, 692, 732, 741, 766, 770, 803, 893, 896],
    "16": [89, 235, 277, 345, 365, 395, 435, 439, 455, 484, 531, 553, 560, 601, 621, 634, 642, 646, 667, 668, 674, 685, 710, 720, 727, 729, 746, 757, 803, 810, 830, 842, 844, 864, 884, 885, 889, 894, 895],
    "32": [28, 113, 155, 187, 215, 229, 265, 273, 276, 283, 292, 301, 323, 326, 329, 336, 337, 351, 359, 366, 374, 393, 405, 414, 417, 419, 431, 444, 447, 452, 454, 472, 476, 498, 519, 556, 567, 572, 575, 579, 586, 602, 610, 611, 639, 640, 648, 656, 657, 659, 667, 674, 687, 689, 693, 712, 716, 721, 724, 728, 729, 730, 738, 740, 745, 766, 770, 782, 791, 794, 796, 799, 801, 811, 812, 817, 819, 820, 833, 841, 843, 854, 859, 867, 870, 871, 878, 879, 887, 890, 893, 898]
}


def batch_sequence_removal(df: pd.DataFrame, batch_size: int, sequence_length: int):
    return df[~((df['batch_size'] == batch_size) & (df['sequence_length'] == sequence_length))]


def get_cleaned_train_flops():
    df = pd.read_csv(get_adapters_path() / 'train_flops_table_v2.csv')
    for key, value in removals.items():
        for sl in value:
            df = batch_sequence_removal(df, int(key), sl)
    return df


def get_cleaned_train_flops_per_batch(batch_size: int):
    df = get_cleaned_train_flops()
    return df[df["batch_size"] == batch_size]
