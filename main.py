data_file_list=[]
metadata_file_list=[]
import os
import utils

base_dir = os.path.dirname(os.path.abspath(__file__))
target_dir = os.path.join(base_dir, '血清多组学_急性脑卒中')
for root, dirs, files in os.walk(target_dir):
    for file in files:
        if file.endswith('_Results.txt'):
            data_file_list.append(os.path.join(root, file))
        elif file.endswith('.txt') and ('HILIC' in file or'RP' in file):
            metadata_file_list.append(os.path.join(root, file))

for i in range(len(data_file_list)):
    utils.data_analysis(data_file_list[i], metadata_file_list[i],outpath=base_dir+"/analysis_results"+f"/{i}")