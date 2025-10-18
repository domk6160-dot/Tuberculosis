import os
import pandas as pd

def create_dataframe(da_path, db_path):
    da_list = os.listdir(da_path)
    db_list = os.listdir(db_path)

    df_da = pd.DataFrame(da_list, columns=['fname'])
    df_da['data_source'] = 'da'
    df_da['file_type'] = 'jpg'

    df_db = pd.DataFrame(db_list, columns=['fname'])
    df_db['data_source'] = 'db'
    df_db['file_type'] = 'dicom'

    df_data = pd.concat([df_da, df_db], axis=0)

    # Label
    df_data['label'] = df_data['fname'].apply(lambda x: 'tb' if x.split('_')[2][0] == 'p' else 'no_tb')
    df_data['target'] = df_data['label'].map({'no_tb':0, 'tb':1})

    # Train/test split
    df_data['split'] = df_data['fname'].apply(lambda x: x.split('_')[1])

    # Path
    df_data['path'] = df_data.apply(
        lambda row: da_path+row['fname'] if row['data_source']=='da' else db_path+row['fname'], axis=1
    )
    return df_data
